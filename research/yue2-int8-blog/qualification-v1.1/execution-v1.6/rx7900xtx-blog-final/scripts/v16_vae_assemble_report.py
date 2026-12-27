import json, hashlib
from pathlib import Path
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
A=F/'analysis/f04_vae_v16'
p1=(A/'_report_part1.md').read_text(); q8=(A/'_report_quality.md').read_text(); tail=(A/'_report_tail.md').read_text()
verdict=(A/'_report_verdict.md').read_text()
assert '<!--VERDICT-->' in p1
p1=p1.replace('<!--VERDICT-->', verdict.rstrip()+'\n')
report=p1.rstrip()+'\n\n'+q8.rstrip()+'\n\n'+tail.rstrip()+'\n'
(F/'V16_F04_VAE_REPORT.md').write_text(report)
print('report bytes', len(report), 'lines', report.count(chr(10)))
# sha sums
files=['V16_F04_VAE_REPORT.md','analysis/f04_vae_v16/V16_F04_SUMMARY.json','analysis/f04_vae_v16/PREREGISTRATION_V16_F04.json','analysis/f04_vae_v16/PREREGISTRATION_V16_F04_ADDENDUM_1.json','analysis/f04_vae_v16/VAE_NUMERICS_V16.json','analysis/f04_vae_v16/VAE_REPEATABILITY_V16.json','analysis/f04_vae_v16/VAE_TIMING_SUMMARY_V16.json','analysis/f04_vae_v16/VAE_TIMING_RAW_V16.csv','analysis/f04_vae_v16/VAE_BOUNDARY_TESTS_V16.json','analysis/f04_vae_v16/V1_IDENTITY_CHECK.json','analysis/f04_vae_v16/V16_F04_QUALITY_ANALYSIS.json','analysis/f04_vae_v16/selected_prompts_24.csv','analysis/f04_vae_v16/latents_manifest.jsonl']
lines=[]
for f in files:
    p=F/f; lines.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+f)
(F/'analysis/f04_vae_v16/F04_SHA256SUMS.txt').write_text('\n'.join(lines)+'\n')
print('sha sums',len(lines))