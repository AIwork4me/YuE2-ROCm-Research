#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
python3 - <<'PY'
import json, torch, os
p=torch.cuda.get_device_properties(0)
print(json.dumps({'torch':torch.__version__,'hip':torch.version.hip,'name':p.name,'arch':p.gcnArchName,'mem':p.total_memory,'cuda_initialized':torch.cuda.is_initialized(),'pid':os.getpid()}))
print('max_allocated', torch.cuda.max_memory_allocated())
PY
