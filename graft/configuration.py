import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Member:
    peer: tuple
    client: tuple
    listen: str | None
    joining: bool = False


def parse_address(text):
    if not isinstance(text, str):
        raise ValueError(f"an address must be text like host:port, got {text!r}")

    host, colon, port = text.rpartition(":")

    if not host or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError(f"an address must look like host:port, got {text!r}")

    return host, int(port)


def parse_member(node_id, raw):
    if not isinstance(node_id, str) or node_id == "":
        raise ValueError("a node id must be filled text")

    if not isinstance(raw, dict) or not {"peer", "client"} <= set(raw) <= {"peer", "client", "listen", "joining"}:
        raise ValueError(f"node {node_id} needs peer and client, and may have listen")

    listen = raw.get("listen")
    joining = raw.get("joining", False)

    if type(joining) is not bool:
        raise ValueError(f"node {node_id} has a joining mark that is not true or false")

    if "listen" in raw and (not isinstance(listen, str) or listen == ""):
        raise ValueError(f"node {node_id} has a listen host that is not filled text")

    return Member(parse_address(raw["peer"]), parse_address(raw["client"]), listen, joining)


def parse_configuration(raw):
    if not isinstance(raw, dict) or set(raw) != {"nodes"}:
        raise ValueError("the file must hold exactly one object named nodes")

    if not isinstance(raw["nodes"], dict) or not raw["nodes"]:
        raise ValueError("nodes must name at least one node")

    configuration = {node_id: parse_member(node_id, node) for node_id, node in raw["nodes"].items()}
    
    if all(member.joining for member in configuration.values()):
        raise ValueError("at least one node must be a member from the start")
    
    addresses = [address for member in configuration.values() for address in (member.peer, member.client)]

    if len(set(addresses)) != len(addresses):
        raise ValueError("two ports share one address")

    return configuration


def load_configuration(path):
    with open(path) as file:
        text = file.read()

    try:
        return parse_configuration(json.loads(text))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error