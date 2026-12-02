#!/bin/zsh
# Tick every 1000 steps from $1 until training exits; exits after each tick so the harness notifies.
ALLOW_BATTERY=1 ${0:A:h}/wait_tick.sh $1
