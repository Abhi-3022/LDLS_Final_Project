#!/usr/bin/env bash
# Clone the two upstream dependencies at the exact commits this project was built and run with.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
clone() {   # url dir commit
    [[ -d "third_party/$2/.git" ]] || git clone "$1" "third_party/$2"
    git -C "third_party/$2" fetch --quiet origin "$3" || true
    git -C "third_party/$2" checkout --quiet "$3"
    echo "$2 @ $(git -C "third_party/$2" rev-parse --short HEAD)"
}
clone https://github.com/ggml-org/llama.cpp llama.cpp e30ad80fd7fa09a858bf8b8f4118e6479809486e
clone https://github.com/dcll-iiitd/Bhaskera.git Bhaskera 3e2af08df356fea3368d43b9ce1473dd0a1dd20f
