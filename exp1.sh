#!/bin/bash

# 覆盖全局 proxy
export HTTP_PROXY="http://raojiyong:YQ8gwsrMtL62a6qHS0wMKOBVuVCeioQmcPDa5PhBrpMcY2fcJ4inBTWvAhCc@127.0.0.1:23128"
export HTTPS_PROXY="$HTTP_PROXY"
unset http_proxy https_proxy

python orchestrator.py

