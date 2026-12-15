# The one GPU-fault classifier of the network-insight run scripts (sourced by gpu_watch.sh and
# phase6/run_gpu.sh): reads log lines on stdin, prints the first that reports a fault. Fault tags are
# [GPU-ERR], [GPU-INFLIGHT] and [GPU-SYSLOG]; a [GPU-SYSLOG] line that is the monitor's own status
# (monitoring…, monitor start, unavailable, available again, poll requested) reports none. The status
# words are matched right after the tag, so they never hide a fault named elsewhere on a line.
gpu_fault_line() {
  grep -E '\[GPU-ERR\]|\[GPU-SYSLOG\]|\[GPU-INFLIGHT\]' \
    | grep -v -E '^[^[]*\[GPU-SYSLOG\] (monitoring|monitor start|unavailable|available again|poll requested)' | head -1
}
