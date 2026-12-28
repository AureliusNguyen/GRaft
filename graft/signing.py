import hashlib
import os
from collections import OrderedDict

from dataclasses import asdict, dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from graft.raft.messages import AppendEntries, AppendEntriesResponse, InstallSnapshot, PreVote, PreVoteResponse, RequestVote, RequestVoteResponse
from graft.pbft.messages import Commit, PrePrepare, Prepare, ViewChange, NewView, Checkpoint, Request, Reply, Fetch, Data, Status
from graft.serialization import json_bytes

MESSAGE_TYPES = (RequestVote, RequestVoteResponse, AppendEntries, AppendEntriesResponse, InstallSnapshot, PreVote, PreVoteResponse, PrePrepare, Prepare, Commit, ViewChange, NewView, Checkpoint, Request, Reply, Fetch, Data, Status)

MAX_REMEMBERED = 20_000

@dataclass(frozen=True)
class SignedMessage:
    message: object
    signature: bytes
    
def generate_private_key() -> bytes:
    return Ed25519PrivateKey.generate().private_bytes_raw()

def private_key_from_bytes(private_key):
    if not isinstance(private_key, bytes) or len(private_key) != 32:
        raise ValueError("A private key is 32 bytes")

    return Ed25519PrivateKey.from_private_bytes(private_key)

def save_private_key(path, private_key):
    file_descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)

    with open(file_descriptor, "w") as file:
        file.write(private_key.hex())
        
def load_private_key(path) -> bytes:
    with open(path, "r") as file:
        private_key = bytes.fromhex(file.read())
    
    if len(private_key) != 32:
        raise ValueError("A private key is 32 bytes")
    
    return private_key

def public_key_from_bytes(public_key):
    if not isinstance(public_key, bytes) or len(public_key) != 32:
        raise ValueError("A public key is 32 bytes")

    return Ed25519PublicKey.from_public_bytes(public_key)

def public_key_of(private_key) -> bytes:
    return private_key_from_bytes(private_key).public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

def bytes_to_sign(message) -> bytes:
    if type(message) not in MESSAGE_TYPES:
        raise TypeError(f"Not a message: {message!r}")

    return json_bytes({"type": type(message).__name__, **asdict(message)})

def signer_of(message) -> str:
    return message.client if isinstance(message, Request) else message.sender

def digest(requests) -> str:
    return hashlib.sha256(json_bytes([asdict(request) for request in requests])).hexdigest()

class Signer:
    def __init__(self, node_id, private_key):
        self.node_id = node_id
        self.private_key = private_key_from_bytes(private_key)

    def sign(self, message) -> SignedMessage:
        data = bytes_to_sign(message)

        if signer_of(message) != self.node_id:
            raise ValueError("A node signs only its own messages")

        return SignedMessage(message, self.private_key.sign(data))


class Verifier:
    def __init__(self, public_keys):
        self.public_keys = {node_id: public_key_from_bytes(key) for node_id, key in public_keys.items()}
        self.remembered = OrderedDict()

    def verify(self, signed) -> bool:
        if not isinstance(signed, SignedMessage) or type(signed.message) not in MESSAGE_TYPES:
            return False

        key = self.public_keys.get(signer_of(signed.message))

        if key is None or not isinstance(signed.signature, bytes):
            return False

        data = bytes_to_sign(signed.message)
        seen = (signer_of(signed.message), signed.signature, hashlib.sha256(data).digest())

        if seen in self.remembered:
            return True

        try:
            key.verify(signed.signature, data)
        except InvalidSignature:
            return False

        self.remember(seen)

        return True

    def remember(self, seen):
        self.remembered[seen] = None

        if len(self.remembered) > MAX_REMEMBERED:
            self.remembered.popitem(last=False)