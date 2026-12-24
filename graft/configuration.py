import json
import re
from dataclasses import dataclass

PROTOCOLS = ("raft", "pbft")
PUBLIC_KEY_PATTERN = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class Member:
    peer: tuple
    client: tuple
    listen: str | None
    joining: bool = False
    public_key: bytes | None = None


@dataclass(frozen=True)
class Cluster:
    protocol: str
    configuration: dict
    client_public_keys: dict

    @property
    def peer_addresses(self) -> dict:
        return {node_id: member.peer for node_id, member in self.configuration.items()}

    @property
    def client_addresses(self) -> dict:
        return {node_id: member.client for node_id, member in self.configuration.items()}

    @property
    def public_keys(self) -> dict:
        return {node_id: member.public_key for node_id, member in self.configuration.items()}


def parse_address(text):
    if not isinstance(text, str):
        raise ValueError(f"an address must be text like host:port, got {text!r}")

    host, colon, port = text.rpartition(":")

    if not host or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError(f"an address must look like host:port, got {text!r}")

    return host, int(port)


def parse_public_key(text):
    if not isinstance(text, str) or not PUBLIC_KEY_PATTERN.fullmatch(text):
        raise ValueError(f"a public key is 64 hex digits in lower case, got {text!r}")

    return bytes.fromhex(text)


def parse_member(node_id, raw):
    if not isinstance(node_id, str) or node_id == "":
        raise ValueError("a node id must be filled text")

    if not isinstance(raw, dict) or not {"peer", "client"} <= set(raw) <= {"peer", "client", "listen", "joining", "public_key"}:
        raise ValueError(f"node {node_id} needs peer and client, and may have listen, joining and public_key")

    listen = raw.get("listen")
    joining = raw.get("joining", False)
    public_key = parse_public_key(raw["public_key"]) if "public_key" in raw else None

    if type(joining) is not bool:
        raise ValueError(f"node {node_id} has a joining mark that is not true or false")

    if "listen" in raw and (not isinstance(listen, str) or listen == ""):
        raise ValueError(f"node {node_id} has a listen host that is not filled text")

    return Member(parse_address(raw["peer"]), parse_address(raw["client"]), listen, joining, public_key)


def parse_configuration(nodes):
    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("nodes must name at least one node")

    configuration = {node_id: parse_member(node_id, node) for node_id, node in nodes.items()}

    if all(member.joining for member in configuration.values()):
        raise ValueError("at least one node must be a member from the start")

    addresses = [address for member in configuration.values() for address in (member.peer, member.client)]

    if len(set(addresses)) != len(addresses):
        raise ValueError("two ports share one address")

    public_keys = [member.public_key for member in configuration.values() if member.public_key is not None]

    if len(set(public_keys)) != len(public_keys):
        raise ValueError("two nodes share one public key")

    return configuration


def parse_clients(clients):
    if not isinstance(clients, dict) or "" in clients:
        raise ValueError("clients must be an object of client ids and their public keys")

    return {client: parse_public_key(key) for client, key in clients.items()}


def parse_cluster(raw):
    if not isinstance(raw, dict) or not {"nodes"} <= set(raw) <= {"nodes", "protocol", "clients"}:
        raise ValueError("the file must hold nodes, and may hold protocol and clients")

    protocol = raw.get("protocol", "raft")

    if protocol not in PROTOCOLS:
        raise ValueError(f"the protocol must be one of {PROTOCOLS}, got {protocol!r}")

    configuration = parse_configuration(raw["nodes"])
    client_public_keys = parse_clients(raw.get("clients", {}))

    if set(client_public_keys) & set(configuration):
        raise ValueError("a client cannot share an id with a node")

    if protocol == "pbft" and any(member.joining for member in configuration.values()):
        raise ValueError("a PBFT cluster cannot have joining nodes")

    return Cluster(protocol, configuration, client_public_keys)


def load_cluster(path):
    with open(path) as file:
        text = file.read()

    try:
        return parse_cluster(json.loads(text))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
