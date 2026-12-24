from graft.pbft.messages import Reply, Request
from graft.serialization import json_bytes
from graft.signing import Signer, Verifier
from collections import Counter

class Client:
    def __init__(self, client_id, private_key, public_keys):
        self.client_id = client_id
        self.signer = Signer(client_id, private_key)
        self.verifier = Verifier(public_keys)
        self.f = (len(public_keys) - 1) // 3
        self.timestamp = 0
        self.results = {}
        
    def request(self, operation, timestamp=None):
        if timestamp is None:
            timestamp = self.timestamp + 1
            
        if timestamp <= self.timestamp:
            raise ValueError("A timestamp must be later than the one before")
        
        self.timestamp = timestamp
        self.results = {}
        
        return self.signer.sign(Request(operation, self.timestamp, self.client_id))
    
    def handle_reply(self, signed):
        if not self.verifier.verify(signed) or not isinstance(signed.message, Reply):
            return
    
        reply = signed.message

        if (reply.client, reply.timestamp) == (self.client_id, self.timestamp):
            self.results[reply.sender] = reply.result
        
    def accepted_result(self):
        matching = Counter(json_bytes(result) for result in self.results.values())
        
        for result in self.results.values():
            if matching[json_bytes(result)] > self.f:
                return result
        
        return None
    
    