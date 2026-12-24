import json

from graft.api import ClientApi, refusal
from graft.pbft.messages import Request
from graft.signing import SignedMessage
from graft.transport.http_json.serde import deserialize, serialize

REQUEST_PATH = "/request"


class PbftApi(ClientApi):
    def respond_to_request(self, method, path, body, request_id):
        if method != "POST" or path != REQUEST_PATH:
            return refusal(404, "not_found")

        try:
            signed = deserialize(body)
        except (ValueError, RecursionError):
            signed = None

        if not isinstance(signed, SignedMessage) or not isinstance(signed.message, Request):
            return refusal(400, "the body must be a signed request")

        reply = self.wait(self.server.submit(signed))

        if reply is None:
            return refusal(403, "refused")

        return 200, json.loads(serialize(reply)), {}
