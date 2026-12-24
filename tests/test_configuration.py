"""The cluster file names every node with its peer and client address, and a bad file is refused with a clear error."""

import json

import pytest

from graft.configuration import Cluster, Member, load_cluster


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
    configuration = load_cluster(write(tmp_path, three_nodes())).configuration
    assert configuration == {
        "a": Member(peer=("10.0.1.10", 9000), client=("10.0.1.10", 9100), listen=None),
        "b": Member(peer=("10.0.2.10", 9000), client=("10.0.2.10", 9100), listen=None),
        "c": Member(peer=("10.0.3.10", 9000), client=("10.0.3.10", 9100), listen=None),
    }


def test_nodes_keep_the_order_of_the_file(tmp_path):
    content = {"nodes": {name: {"peer": f"h:{port}", "client": f"h:{port + 100}"} for name, port in [("z", 1), ("m", 2), ("a", 3)]}}
    assert list(load_cluster(write(tmp_path, content)).configuration) == ["z", "m", "a"]


def test_ports_are_numbers_and_hosts_are_text(tmp_path):
    member = load_cluster(write(tmp_path, three_nodes())).configuration["b"]
    assert member.peer == ("10.0.2.10", 9000)
    assert type(member.peer[1]) is int and type(member.client[1]) is int
    assert type(member.peer) is tuple and type(member.client) is tuple


def test_a_host_may_be_a_name(tmp_path):
    content = {"nodes": {"a": {"peer": "node-a.internal:9000", "client": "localhost:9100"}}}
    member = load_cluster(write(tmp_path, content)).configuration["a"]
    assert member == Member(peer=("node-a.internal", 9000), client=("localhost", 9100), listen=None)


def test_a_node_may_name_the_host_it_listens_on(tmp_path):
    content = three_nodes()
    content["nodes"]["a"]["listen"] = "0.0.0.0"
    configuration = load_cluster(write(tmp_path, content)).configuration
    assert configuration["a"].listen == "0.0.0.0"
    assert configuration["b"].listen is None


def test_the_path_may_be_given_as_text(tmp_path):
    path = write(tmp_path, three_nodes())
    assert load_cluster(str(path)).configuration == load_cluster(path).configuration


def test_a_member_compares_by_value_and_cannot_be_changed():
    member = Member(peer=("h", 1), client=("h", 2), listen=None)
    assert member == Member(peer=("h", 1), client=("h", 2), listen=None)
    with pytest.raises(AttributeError):
        member.listen = "0.0.0.0"


def test_one_node_or_many_nodes_are_both_fine(tmp_path):
    one = {"nodes": {"only": {"peer": "h:1", "client": "h:2"}}}
    assert list(load_cluster(write(tmp_path, one)).configuration) == ["only"]
    seven = {"nodes": {f"n{number}": {"peer": f"h:{number}", "client": f"h:{number + 100}"} for number in range(1, 8)}}
    assert len(load_cluster(write(tmp_path, seven)).configuration) == 7


def test_a_missing_file_is_reported_as_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cluster(tmp_path / "nowhere.json").configuration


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
        load_cluster(write(tmp_path, content)).configuration


@pytest.mark.parametrize(
    "address",
    ["h", "h:", ":9000", "h:port", "h:0", "h:-1", "h:65536", "h:9000.5", "h: 9000", "", 9000, None, ["h", 9000], "h:90:00x"],
)
@pytest.mark.parametrize("which", ["peer", "client"])
def test_an_address_that_is_not_host_and_port_is_refused(tmp_path, which, address):
    content = three_nodes()
    content["nodes"]["b"][which] = address
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content)).configuration


@pytest.mark.parametrize("port", [1, 80, 65535])
def test_any_real_port_is_accepted(tmp_path, port):
    content = {"nodes": {"a": {"peer": f"h:{port}", "client": "other:5"}}}
    assert load_cluster(write(tmp_path, content)).configuration["a"].peer == ("h", port)


def test_two_nodes_may_not_share_an_address(tmp_path):
    content = three_nodes()
    content["nodes"]["c"]["peer"] = content["nodes"]["a"]["peer"]
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content)).configuration
    content = three_nodes()
    content["nodes"]["c"]["client"] = content["nodes"]["b"]["client"]
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content)).configuration


def test_one_node_may_not_use_one_address_for_both_ports(tmp_path):
    content = three_nodes()
    content["nodes"]["a"]["client"] = content["nodes"]["a"]["peer"]
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content)).configuration


def test_a_peer_address_of_one_node_may_not_be_the_client_address_of_another(tmp_path):
    content = three_nodes()
    content["nodes"]["b"]["client"] = content["nodes"]["a"]["peer"]
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content)).configuration


def test_the_same_port_on_different_hosts_is_fine(tmp_path):
    assert len(load_cluster(write(tmp_path, three_nodes())).configuration) == 3


def test_the_error_names_the_file(tmp_path):
    path = write(tmp_path, "not json")
    with pytest.raises(ValueError) as error:
        load_cluster(path).configuration
    assert "cluster.json" in str(error.value)


def test_a_node_is_a_member_from_the_start_unless_it_is_marked_as_joining(tmp_path):
    content = three_nodes()
    content["nodes"]["d"] = {"peer": "10.0.4.10:9000", "client": "10.0.4.10:9100", "joining": True}
    content["nodes"]["c"]["joining"] = False
    configuration = load_cluster(write(tmp_path, content)).configuration
    assert {node_id: member.joining for node_id, member in configuration.items()} == {"a": False, "b": False, "c": False, "d": True}
    assert configuration["d"] == Member(peer=("10.0.4.10", 9000), client=("10.0.4.10", 9100), listen=None, joining=True)
    assert configuration["a"] == Member(peer=("10.0.1.10", 9000), client=("10.0.1.10", 9100), listen=None)


@pytest.mark.parametrize("mark", ["true", "yes", 1, 0, None, [], {}])
def test_a_joining_mark_that_is_not_true_or_false_is_refused(tmp_path, mark):
    content = three_nodes()
    content["nodes"]["c"]["joining"] = mark
    with pytest.raises(ValueError, match="c"):
        load_cluster(write(tmp_path, content)).configuration


def test_a_file_in_which_every_node_is_joining_is_refused(tmp_path):
    content = three_nodes()
    for node in content["nodes"].values():
        node["joining"] = True
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content)).configuration


KEY_A = "0a" * 32
KEY_B = "0b" * 32
KEY_C = "0c" * 32
KEY_D = "0d" * 32


def pbft_nodes():
    content = three_nodes()
    content["nodes"]["d"] = {"peer": "10.0.4.10:9000", "client": "10.0.4.10:9100"}
    for node_id, key in zip("abcd", (KEY_A, KEY_B, KEY_C, KEY_D)):
        content["nodes"][node_id]["public_key"] = key
    content["protocol"] = "pbft"
    content["clients"] = {"c1": "c1" * 32, "c2": "c2" * 32}
    return content


def test_a_file_without_a_protocol_describes_a_raft_cluster_without_clients(tmp_path):
    cluster = load_cluster(write(tmp_path, three_nodes()))
    assert cluster == Cluster(protocol="raft", configuration=cluster.configuration, client_public_keys={})
    assert list(cluster.configuration) == ["a", "b", "c"]
    assert all(member.public_key is None for member in cluster.configuration.values())


@pytest.mark.parametrize("protocol", ["raft", "pbft"])
def test_the_file_may_name_its_protocol(tmp_path, protocol):
    content = three_nodes()
    content["protocol"] = protocol
    assert load_cluster(write(tmp_path, content)).protocol == protocol


@pytest.mark.parametrize("protocol", ["paxos", "PBFT", "Raft", "", None, 1, True, ["pbft"], {"pbft": True}])
def test_a_protocol_that_is_not_raft_or_pbft_is_refused(tmp_path, protocol):
    content = three_nodes()
    content["protocol"] = protocol
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content))


def test_a_pbft_file_gives_every_node_its_public_key_as_bytes_and_every_client_its_key(tmp_path):
    cluster = load_cluster(write(tmp_path, pbft_nodes()))
    assert cluster.protocol == "pbft"
    assert {node_id: member.public_key for node_id, member in cluster.configuration.items()} == {
        "a": bytes.fromhex(KEY_A),
        "b": bytes.fromhex(KEY_B),
        "c": bytes.fromhex(KEY_C),
        "d": bytes.fromhex(KEY_D),
    }
    assert cluster.configuration["b"] == Member(peer=("10.0.2.10", 9000), client=("10.0.2.10", 9100), listen=None, joining=False, public_key=bytes.fromhex(KEY_B))
    assert cluster.client_public_keys == {"c1": bytes.fromhex("c1" * 32), "c2": bytes.fromhex("c2" * 32)}
    assert all(type(key) is bytes and len(key) == 32 for key in cluster.client_public_keys.values())


def test_a_cluster_compares_by_value_and_cannot_be_changed():
    cluster = Cluster(protocol="pbft", configuration={}, client_public_keys={})
    assert cluster == Cluster(protocol="pbft", configuration={}, client_public_keys={})
    assert cluster != Cluster(protocol="raft", configuration={}, client_public_keys={})
    with pytest.raises(AttributeError):
        cluster.protocol = "raft"


def test_a_pbft_file_may_leave_out_public_keys_so_that_nodes_can_be_created_first(tmp_path):
    content = pbft_nodes()
    del content["nodes"]["b"]["public_key"]
    del content["nodes"]["d"]["public_key"]
    cluster = load_cluster(write(tmp_path, content))
    assert [node_id for node_id, member in cluster.configuration.items() if member.public_key is None] == ["b", "d"]


def test_a_pbft_file_may_have_no_clients(tmp_path):
    content = pbft_nodes()
    del content["clients"]
    assert load_cluster(write(tmp_path, content)).client_public_keys == {}
    content["clients"] = {}
    assert load_cluster(write(tmp_path, content)).client_public_keys == {}


BAD_KEYS = [
    "",
    "0a" * 31,
    "0a" * 33,
    "0A" * 32,
    "0g" * 32,
    " " + "0a" * 31 + "0",
    "0a" * 31 + " a",
    "0x" + "0a" * 31,
    "0a" * 32 + "\n",
    None,
    7,
    True,
    ["0a" * 32],
    {"key": "0a" * 32},
]


@pytest.mark.parametrize("key", BAD_KEYS)
def test_a_public_key_of_a_node_that_is_not_64_hex_digits_in_lower_case_is_refused(tmp_path, key):
    content = pbft_nodes()
    content["nodes"]["c"]["public_key"] = key
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content))


@pytest.mark.parametrize("key", BAD_KEYS)
def test_a_public_key_of_a_client_that_is_not_64_hex_digits_in_lower_case_is_refused(tmp_path, key):
    content = pbft_nodes()
    content["clients"]["c2"] = key
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content))


@pytest.mark.parametrize("clients", [[], "c1", 1, None, True, [["c1", "c1" * 32]], {"": "c1" * 32}])
def test_clients_that_are_not_an_object_of_named_clients_are_refused(tmp_path, clients):
    content = pbft_nodes()
    content["clients"] = clients
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content))


def test_two_nodes_may_not_share_a_public_key(tmp_path):
    content = pbft_nodes()
    content["nodes"]["d"]["public_key"] = KEY_A
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content))


def test_a_client_may_not_share_an_id_with_a_node(tmp_path):
    content = pbft_nodes()
    content["clients"]["b"] = "cb" * 32
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content))


def test_a_pbft_file_with_a_joining_node_is_refused_and_a_raft_file_with_one_is_not(tmp_path):
    content = pbft_nodes()
    content["nodes"]["d"]["joining"] = True
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content))
    content["protocol"] = "raft"
    assert load_cluster(write(tmp_path, content)).configuration["d"].joining is True
    del content["protocol"]
    assert load_cluster(write(tmp_path, content)).configuration["d"].joining is True


def test_a_joining_mark_that_is_false_is_fine_in_a_pbft_file(tmp_path):
    content = pbft_nodes()
    content["nodes"]["d"]["joining"] = False
    assert load_cluster(write(tmp_path, content)).protocol == "pbft"


def test_a_raft_file_may_carry_public_keys_and_clients(tmp_path):
    content = pbft_nodes()
    content["protocol"] = "raft"
    cluster = load_cluster(write(tmp_path, content))
    assert cluster.configuration["a"].public_key == bytes.fromhex(KEY_A)
    assert list(cluster.client_public_keys) == ["c1", "c2"]


@pytest.mark.parametrize("extra", ["servers", "client", "protocols", "keys"])
def test_a_part_of_the_file_that_has_no_meaning_is_refused(tmp_path, extra):
    content = pbft_nodes()
    content[extra] = {}
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content))


def test_a_file_with_a_protocol_and_clients_but_no_nodes_is_refused(tmp_path):
    content = pbft_nodes()
    del content["nodes"]
    with pytest.raises(ValueError):
        load_cluster(write(tmp_path, content))


def test_a_cluster_gives_the_addresses_and_public_keys_of_its_nodes_by_id():
    members = {
        "a": Member(("host-a", 1), ("host-a", 2), None, public_key=b"a" * 32),
        "b": Member(("host-b", 3), ("host-b", 4), None),
    }
    cluster = Cluster(protocol="pbft", configuration=members, client_public_keys={"c1": b"c" * 32})
    assert cluster.peer_addresses == {"a": ("host-a", 1), "b": ("host-b", 3)}
    assert cluster.client_addresses == {"a": ("host-a", 2), "b": ("host-b", 4)}
    assert cluster.public_keys == {"a": b"a" * 32, "b": None}
