# python3 run_traitor.py answers a cluster.json data http    run node a, which lies to its clients
# python3 run_traitor.py stories a cluster.json data http    tells different replicas different things (PBFT)
# python3 run_traitor.py ignores a cluster.json data http    never proposes the requests of one client (PBFT)
#
# For fault injection only. run_byzantine.py starts these nodes by itself.

import sys

from graft.configuration import load_cluster
from graft.fault_injection.traitor import LIES
from run_node import PROTOCOLS


def main(lie=None, node_id=None, cluster_file=None, data_dir=None, transport_name=None):
    if transport_name is None or not any(lie in lies for lies in LIES.values()):
        sys.exit("use: run_traitor.py answers|stories|ignores <node_id> <cluster_file> <data_dir> <transport>")

    cluster = load_cluster(cluster_file)
    PROTOCOLS[cluster.protocol].run(node_id, cluster, data_dir, transport_name, LIES[cluster.protocol][lie])


if __name__ == "__main__":
    main(*sys.argv[1:])
