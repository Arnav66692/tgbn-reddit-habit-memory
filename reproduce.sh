#!/bin/sh
set -eu
. ./env.sh
mkdir -p data
build() {
    "${CXX:-c++}" -std=c++17 -O3 -shared -fPIC habits.cpp -o data/habits.so
    python checks.py
}
case "${1:-}" in
    validation)
        if [ ! -f data/reddit.zip ]; then
            curl -fLsS --retry 5 -o data/reddit.zip.part "$(python prepare.py url)"
            mv data/reddit.zip.part data/reddit.zip
        fi
        build
        python prepare.py validation
        python samples.py train
        python evaluate.py fit
        python evaluate.py validation
        ;;
    test)
        python lock.py
        build
        python prepare.py final
        python evaluate.py test
        ;;
    controls)
        build
        python metric.py
        python samples.py
        python ranker.py
        ;;
    *) echo "Choose validation, test or controls" >&2; exit 2;;
esac
