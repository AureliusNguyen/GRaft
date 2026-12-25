"""The view change timer belongs to the request that has waited longest, so a primary cannot ignore one client while it serves the others."""

import pytest

from graft.pbft.messages import ViewChange
from graft.pbft.replica import Replica
from tests.pbft_samples import CLIENT_PUBLIC_KEYS, IDS, KEYS, PUBLIC_KEYS, commit, pre_prepare, prepare, sign, signed_request
from tests.pbft_server_cluster import VIEW_CHANGE_TIMEOUT, PbftServerCluster

TIMEOUT = 10
NEVER = 10_000


def request(client, timestamp):
    return signed_request({"op": "set", "key": client, "value": timestamp}, timestamp, client)


def replica(replica_id="c"):
    return Replica(replica_id, KEYS[replica_id], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS, view_change_timeout=TIMEOUT, resend_interval=NEVER)


def pass_ticks(backup, ticks):
    for _ in range(ticks):
        assert backup.tick() == []


def ticks_until_a_view_change(backup, limit=100):
    view = backup.view
    for tick in range(1, limit + 1):
        backup.tick()
        if backup.view > view:
            return tick
    return None


def commit_on(backup, signed, sequence_number):
    backup.handle(pre_prepare(signed, sequence_number))
    for sender in IDS:
        if sender not in ("a", backup.replica_id):
            backup.handle(prepare(sender, signed, sequence_number))
    for sender in IDS:
        if sender != backup.replica_id:
            backup.handle(commit(sender, signed, sequence_number))
    assert backup.commit_index == sequence_number


def test_serving_a_client_that_came_later_does_not_restart_the_timer():
    backup = replica()
    backup.handle_request(request("c1", 1))
    backup.handle_request(request("c2", 1))
    pass_ticks(backup, 6)
    commit_on(backup, request("c2", 1), 1)
    assert ticks_until_a_view_change(backup) == 4


def test_a_client_is_not_ignored_forever_while_another_one_is_served_again_and_again():
    backup = replica()
    backup.handle_request(request("c1", 1))
    for number in range(1, 4):
        backup.handle_request(request("c2", number))
        pass_ticks(backup, 3)
        commit_on(backup, request("c2", number), number)
    assert ticks_until_a_view_change(backup) == 1


def test_serving_the_oldest_request_gives_the_next_one_a_full_timeout():
    backup = replica()
    backup.handle_request(request("c1", 1))
    pass_ticks(backup, 3)
    backup.handle_request(request("c2", 1))
    pass_ticks(backup, 5)
    commit_on(backup, request("c1", 1), 1)
    assert ticks_until_a_view_change(backup) == TIMEOUT


def test_the_order_of_arrival_decides_who_is_oldest_and_not_the_timestamp_or_the_name():
    backup = replica()
    backup.handle_request(request("c3", 900))
    backup.handle_request(request("c1", 1))
    pass_ticks(backup, 6)
    commit_on(backup, request("c1", 1), 1)
    assert ticks_until_a_view_change(backup) == 4


def test_a_client_that_asks_again_keeps_its_place():
    backup = replica()
    backup.handle_request(request("c1", 1))
    backup.handle_request(request("c2", 1))
    pass_ticks(backup, 6)
    backup.handle_request(request("c1", 1))
    commit_on(backup, request("c2", 1), 1)
    assert ticks_until_a_view_change(backup) == 4


def test_a_newer_request_goes_to_the_back_of_the_line():
    backup = replica()
    backup.handle_request(request("c1", 1))
    backup.handle_request(request("c2", 1))
    pass_ticks(backup, 6)
    backup.handle_request(request("c1", 2))
    assert list(backup.waiting_for) == ["c2", "c1"]
    assert ticks_until_a_view_change(backup) == TIMEOUT


def test_a_client_that_never_waits_for_its_answer_cannot_force_a_view_change():
    backup = replica()
    for number in range(1, 10):
        backup.handle_request(request("c1", number))
        pass_ticks(backup, 3)
    assert backup.view == 0


def test_a_client_that_keeps_sending_newer_requests_cannot_hide_one_that_is_ignored():
    backup = replica()
    backup.handle_request(request("c2", 1))
    backup.handle_request(request("c1", 1))
    pass_ticks(backup, 2)
    backup.handle_request(request("c2", 2))
    for number in range(3, 6):
        pass_ticks(backup, 3)
        backup.handle_request(request("c2", number))
    assert ticks_until_a_view_change(backup) == 1


def wait_after_one_view_change(backup):
    assert ticks_until_a_view_change(backup) == TIMEOUT
    assert backup.timeout == 2 * TIMEOUT


def test_only_serving_the_oldest_request_brings_the_timeout_back_down():
    backup = replica()
    for client in ("c1", "c2"):
        backup.handle_request(request(client, 1))
    wait_after_one_view_change(backup)
    backup.learn_timestamps({"c2": 1})
    assert backup.timeout == 2 * TIMEOUT
    backup.learn_timestamps({"c1": 1})
    assert backup.timeout == TIMEOUT


def test_giving_up_a_request_for_a_newer_one_does_not_bring_the_timeout_back_down():
    backup = replica()
    backup.handle_request(request("c1", 1))
    wait_after_one_view_change(backup)
    backup.handle_request(request("c1", 2))
    assert backup.timeout == 2 * TIMEOUT


@pytest.mark.parametrize("happens", [
    lambda backup: backup.handle_request(request("c1", 2)),
    lambda backup: backup.learn_timestamps({"c1": 1}),
])
def test_requests_do_not_restart_the_wait_for_a_new_view(happens):
    backup = replica()
    backup.handle_request(request("c1", 1))
    wait_after_one_view_change(backup)
    for sender in ("a", "d"):
        backup.handle(sign(ViewChange(sender, 1, (), ())))
    pass_ticks(backup, 15)
    happens(backup)
    assert backup.in_view_change
    assert ticks_until_a_view_change(backup) == 5


@pytest.mark.parametrize("seed", range(5))
def test_a_client_that_the_primary_ignores_is_served_after_a_view_change(seed):
    cluster = PbftServerCluster("abcd", seed)
    primary = cluster.servers["a"].replica
    handle_request = primary.handle_request
    primary.handle_request = lambda signed: [] if signed.message.client == "c1" else handle_request(signed)
    cluster.ask("c1", [{"op": "set", "key": "ignored", "value": 1}])
    for client in ("c2", "c3"):
        cluster.ask(client, [{"op": "set", "key": client, "value": number} for number in range(400)])
    assert cluster.run_until(lambda: any(signed.message.client == "c1" for _, signed, _ in cluster.accepted), limit=6 * VIEW_CHANGE_TIMEOUT)
    assert len(cluster.accepted) > 1
