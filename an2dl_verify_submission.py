"""Compare the original submission inference against the saved Colab validation probabilities."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from an2dl_submission import MEMBERS, run_member, valid_probs


def compare(y, actual, expected):
    a, b = actual.argmax(1), expected.argmax(1)
    return {
        'local_weighted_f1': float(f1_score(y, a, average='weighted')),
        'reference_weighted_f1': float(f1_score(y, b, average='weighted')),
        'local_accuracy': float(accuracy_score(y, a)),
        'reference_accuracy': float(accuracy_score(y, b)),
        'different_predictions': int((a != b).sum()),
        'mean_abs_probability_difference': float(np.abs(actual-expected).mean()),
        'max_abs_probability_difference': float(np.abs(actual-expected).max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    ref = pd.read_csv(root/'validation_reference_R02_F07.csv', dtype={'id':str})
    assert len(ref) == 799 and ref.id.is_unique and ref.label.between(0,9).all()
    ids, y = ref.id.tolist(), ref.label.to_numpy()
    split = pd.read_csv(root/'data/validation_split.csv', dtype={'id':str})
    val = split.loc[split['split']=='validation', ['id','label']].set_index('id')
    assert val.index.is_unique and set(ids)==set(val.index), 'Validation IDs differ from local split'
    assert np.array_equal(val.loc[ids,'label'].to_numpy(),y), 'Validation labels differ'
    image_dir = root/'data/raw/train'
    missing = [i for i in ids if not (image_dir/f'{i}.png').is_file()]
    if missing: raise FileNotFoundError(f'Missing validation images: {missing[:5]}')
    if args.device=='mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable')
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    device=torch.device(args.device)
    out=root/'results/verification_R02_F07'/args.device
    out.mkdir(parents=True,exist_ok=True)
    actual, expected, report = [], [], {}
    for (name, arch, size), prefix in zip(MEMBERS, ('R02','F07')):
        p_ref=ref[[f'{prefix}_p_{i}' for i in range(10)]].to_numpy()
        assert valid_probs(p_ref,len(ids))
        p=run_member(root/'checkpoints'/name,name,arch,size,image_dir,ids,device,16,0,out,False)
        report[prefix]=compare(y,p,p_ref)
        actual.append(p.astype(np.float64)); expected.append(p_ref)
        print(prefix,json.dumps(report[prefix],indent=2),flush=True)
    report['ensemble']=compare(y,np.mean(actual,axis=0),np.mean(expected,axis=0))
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print('\nFINAL COMPARISON\n'+json.dumps(report,indent=2),flush=True)
    print('Saved:',out/'comparison.json')


if __name__=='__main__':
    main()
