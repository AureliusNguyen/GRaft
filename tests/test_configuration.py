"""The cluster file names every node with its peer and client address, and a bad file is refused with a clear error."""

import json

import pytest

from graft.configuration import Member, load_configuration


def write(tmp_path, content):
    path = tmp_path / "cluster.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


def three_nodes():
    return {
        "nodes": {
            "a": {"peer": "10.0.1.10:9000", "client": "10.0.1.10:9100"},
            "b": {"peer": "10.0.2.10:9000", "client": "10.0.2.10:9100"},
            "c": {"peer": "10.0.3.10:9000", "client": "10.0.3.10:9100"},
        }
    }


def test_every_node_is_loaded_with_its_two_addresses(tmp_path):
    configuration = load_configuration(write(tmp_path, three_nodes()))
    assert configuration == {
        "a": Member(peer=("10.0.1.10", 9000), client=("10.0.1.10", 9100), listen=None),
        "b": Member(peer=("10.0.2.10", 9000), client=("10.0.2.10", 9100), listen=None),
        "c": Member(peer=("10.0.3.10", 9000), client=("10.0.3.10", 9100), listen=None),
    }


def test_nodes_keep_the_order_of_the_file(tmp_path):
    content = {"nodes": {name: {"peer": f"h:{port}", "client": f"h:{port + 100}"} for name, port in [("z", 1), ("m", 2), ("a", 3)]}}
    assert list(load_configuration(write(tmp_path, content))) == ["z", "m", "a"]


def test_ports_are_numbers_and_hosts_are_text(tmp_path):
    member = load_configuration(write(tmp_path, three_nodes()))["b"]
    assert member.peer == ("10.0.2.10", 9000)
    assert type(member.peer[1]) is int and type(member.client[1]) is int
    assert type(member.peer) is tuple and type(member.client) is tuple


def test_a_host_may_be_a_name(tmp_path):
    content = {"nodes": {"a": {"peer": "node-a.internal:9000", "client": "localhost:9100"}}}
    member = load_configuration(write(tmp_path, content))["a"]
    assert member == Member(peer=("node-a.internal", 9000), client=("localhost", 9100), listen=None)


def test_a_node_may_name_the_host_it_listens_on(tmp_path):
    content = three_nodes()
    content["nodes"]["a"]["listen"] = "0.0.0.0"
    configuration = load_configuration(write(tmp_path, content))
    assert configuration["a"].listen == "0.0.0.0"
    assert configuration["b"].listen is None


def test_the_path_may_be_given_as_text(tmp_path):
    path = write(tmp_path, three_nodes())
    assert load_configuration(str(path)) == load_configuration(path)


def test_a_member_compares_by_value_and_cannot_be_changed():
    member = Member(peer=("h", 1), client=("h", 2), listen=None)
    assert member == Member(peer=("h", 1), client=("h", 2), listen=None)
    with pytest.raises(AttributeError):
        member.listen = "0.0.0.0"


def test_one_node_or_many_nodes_are_both_fine(tmp_path):
    one = {"nodes": {"only": {"peer": "h:1", "client": "h:2"}}}
    assert list(load_configuration(write(tmp_path, one))) == ["only"]
    seven = {"nodes": {f"n{number}": {"peer": f"h:{number}", "client": f"h:{number + 100}"} for number in range(1, 8)}}
    assert len(load_configuration(write(tmp_path, seven))) == 7


def test_a_missing_file_is_reported_as_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_configuration(tmp_path / "nowhere.json")


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not json",
        "{",
        "[]",
        '"nodes"',
        "{}",
        '{"nodes": {}}',
        '{"nodes": []}',
        '{"nodes": "a"}',
        '{"servers": {"a": {"peer": "h:1", "client": "h:2"}}}',
        '{"nodes": {"a": {"peer": "h:1", "client": "h:2"}}, "extra": 1}',
        '{"nodes": {"": {"peer": "h:1", "client": "h:2"}}}',
        '{"nodes": {"a": "h:1"}}',
        '{"nodes": {"a": {"peer": "h:1"}}}',
        '{"nodes": {"a": {"client": "h:2"}}}',
        '{"nodes": {"a": {"peer": "h:1", "client": "h:2", "port": 3}}}',
        '{"nodes": {"a": {"peer": "h:1", "client": "h:2", "listen": ""}}}',
        '{"nodes": {"a": {"peer": "h:1", "client": "h:2", "listen": 0}}}',
    ],
)
def test_a_file_with_the_wrong_shape_is_refused(tmp_path, content):
    with pytest.raises(ValueError):
        load_configuration(write(tmp_path, content))


@pytest.mark.parametrize(
    "address",
    ["h", "h:", ":9000", "h:port", "h:0", "h:-1", "h:65536", "h:9000.5", "h: 9000", "", 9000, None, ["h", 9000], "h:90:00x"],
)
@pytest.mark.parametrize("which", ["peer", "client"])
def test_an_address_that_is_not_host_and_port_is_refused(tmp_path, which, address):
    content = three_nodes()
    content["nodes"]["b"][which] = address
    with pytest.raises(ValueError):
        load_configuration(write(tmp_path, content))


@pytest.mark.parametrize("port", [1, 80, 65535])
def test_any_real_port_is_accepted(tmp_path, port):
    content = {"nodes": {"a": {"peer": f"h:{port}", "client": "other:5"}}}
    assert load_configuration(write(tmp_path, content))["a"].peer == ("h", port)


def test_two_nodes_may_not_share_an_address(tmp_path):
    content = three_nodes()
    content["nodes"]["c"]["peer"] = content["nodes"]["a"]["peer"]
    with pytest.raises(ValueError):
        load_configuration(write(tmp_path, content))
    content = three_nodes()
    content["nodes"]["c"]["client"] = content["nodes"]["b"]["client"]
    with pytest.raises(ValueError):
        load_configuration(write(tmp_path, content))


def test_one_node_may_not_use_one_address_for_both_ports(tmp_path):
    content = three_nodes()
    content["nodes"]["a"]["client"] = content["nodes"]["a"]["peer"]
    with pytest.raises(ValueError):
        load_configuration(write(tmp_path, content))


def test_a_peer_address_of_one_node_may_not_be_the_client_address_of_another(tmp_path):
    content = three_nodes()
    content["nodes"]["b"]["client"] = content["nodes"]["a"]["peer"]
    with pytest.raises(ValueError):
        load_configuration(write(tmp_path, content))


def test_the_same_port_on_different_hosts_is_fine(tmp_path):
    assert len(load_configuration(write(tmp_path, three_nodes()))) == 3


def test_the_error_names_the_file(tmp_path):
    path = write(tmp_path, "not json")
    with pytest.raises(ValueError) as error:
        load_configuration(path)
    assert "cluster.json" in str(error.value)


def test_a_node_is_a_member_from_the_start_unless_it_is_marked_as_joining(tmp_path):
    content = three_nodes()
    content["nodes"]["d"] = {"peer": "10.0.4.10:9000", "client": "10.0.4.10:9100", "joining": True}
    content["nodes"]["c"]["joining"] = False
    configuration = load_configuration(write(tmp_path, content))
    assert {node_id: member.joining for node_id, member in configuration.items()} == {"a": False, "b": False, "c": False, "d": True}
    assert configuration["d"] == Member(peer=("10.0.4.10", 9000), client=("10.0.4.10", 9100), listen=None, joining=True)
    assert configuration["a"] == Member(peer=("10.0.1.10", 9000), client=("10.0.1.10", 9100), listen=None)


@pytest.mark.parametrize("mark", ["true", "yes", 1, 0, None, [], {}])
def test_a_joining_mark_that_is_not_true_or_false_is_refused(tmp_path, mark):
    content = three_nodes()
    content["nodes"]["c"]["joining"] = mark
    with pytest.raises(ValueError, match="c"):
        load_configuration(write(tmp_path, content))


def test_a_file_in_which_every_node_is_joining_is_refused(tmp_path):
    content = three_nodes()
    for node in content["nodes"].values():
        node["joining"] = True
    with pytest.raises(ValueError):
        load_configuration(write(tmp_path, content))
