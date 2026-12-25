# Reproduction guide

## Environment

Use a separate Python environment and the archived `requirements_full.txt` (torch 2.12.1+cu126, torchvision 0.27.1+cu126, PyAV 18.0.0). Install matching CUDA wheels from the appropriate PyTorch index before remaining packages. The snapshot is not a tested cross-platform lockfile; availability and compatibility must be checked. GTX 1070 Ti and Tesla T4 were used across runs; runtimes are not directly comparable.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.12.1+cu126 torchvision==0.27.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements_full.txt
python exp3_noniid_video_v24.py --help
```

## Data

Obtain UCF101 and HMDB51 from their official providers. Use the archived `splits/ucf101_v2` and `splits/hmdb51_v1` directories with trainlist01.txt, vallist01.txt, testlist01.txt, classInd.txt and split_audit.json. UCF101: 8463 train, 1074 validation, 3783 test; HMDB51: 3060 train, 510 validation, 1530 test. The v24 runner loads train and validation only. Set `$root` to the local video directory. Output directories must not exist.

## Example commands

These are CLI-compatible example configurations inspected against v24, not recovered original command histories or executed reruns. Verify the exact historical runner revision and flags before claiming exact reproduction. In particular v24 does not establish the later discrete ACB implementation; consult archived diagnostic runner and provenance.

```powershell
$root = 'D:\Datasets\UCF101'
$common = @('--root',$root,'--splits','splits/ucf101_v2','--dataset','ucf101','--partition','dirichlet','--beta','0.5','--clients','5','--rounds','5','--seed','42','--local-epochs','1','--batch-size','2','--num-frames','16','--workers','2','--lr','0.0001','--weight-decay','0.05')
python exp3_noniid_video_v24.py @common --method fedavg --output reruns/fedavg42
foreach ($mode in @('stu','magnitude','random')) {
    python exp3_noniid_video_v24.py @common --method fedst --selector matched --selection $mode --fixed-gamma 0.45 --aggregation sample --output "reruns/e13_$mode"
}
```

For 20 rounds, change the rounds argument; for seeds 123/2026 change seed; for IID use `--partition iid`; for HMDB51 change root, dataset and split directory. For FedNova use zero weight decay. The runner supports fedprox, scaffold, fednova, heterofl, fedvit and eftvit. Exact HAA component settings must be checked against the original run configuration rather than inferred solely from folder names. `--smoke` runs one round on subsets and is not a reported full experiment.

## Audit

```powershell
python reproducibility/revision-evidence/audit_results.py
python reproducibility/revision-evidence/audit_incremental.py
```

These scripts check archived logs, not retrained weights or measured network traffic. See the archived provenance and audit files. Some resumed runs lack legacy RNG state; cross-platform continuation is not bitwise deterministic. No rerun was executed during documentation preparation.
