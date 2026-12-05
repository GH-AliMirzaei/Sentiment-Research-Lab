import csv
import sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'src'))
from paperlab.p14_bojic import (load_normalized_csv,ordinal_alpha,icc3_1,safe_corr,analyze,sha256_file)


def demo_rows():
    rows=[]
    for item in range(1,7):
        for coder in range(1,4):
            rows.append(dict(item_id=str(item), annotator_id=f'h{coder}', source='human', model='human',
                             dimension='sentiment', round=1, score=1 + item % 5))
        for r in range(1,4):
            rows.append(dict(item_id=str(item), annotator_id='modelA', source='llm', model='modelA',
                             dimension='sentiment', round=r, score=1 + item % 5))
    return rows


def write_csv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['item_id','annotator_id','source','model','dimension','round','score'])
        writer.writeheader(); writer.writerows(rows)


def test_perfect_alpha():
    assert ordinal_alpha({'a':[1,1,1], 'b':[5,5,5]})==pytest.approx(1)


def test_disagreement_alpha():
    assert ordinal_alpha({'a':[1,5], 'b':[1,5]}) < 1


def test_nonestimable_alpha():
    assert ordinal_alpha({'a':[1], 'b':[2]}) is None


def test_constant_alpha_none():
    assert ordinal_alpha({'a':[3,3], 'b':[3,3]}) is None


def test_icc_perfect_repeat():
    assert icc3_1({'a':{1:1,2:1,3:1},'b':{1:5,2:5,3:5}})['icc3_1']==pytest.approx(1)


def test_icc_missing_panel():
    assert icc3_1({'a':{1:1,2:2},'b':{1:5}})['n_items']==1
    assert icc3_1({'a':{1:1,2:2},'b':{1:5}})['icc3_1'] is None


def test_icc_one_round():
    assert icc3_1({'a':{1:1},'b':{1:5}})['icc3_1'] is None


def test_correlation_perfect():
    assert safe_corr([1,2,3],[2,4,6]) == pytest.approx(1)


def test_correlation_constant_none():
    assert safe_corr([1,1,1],[2,4,6]) is None


def test_analyze_counts():
    x=analyze(demo_rows())
    assert x['items']==6
    assert x['human_annotators']==3
    assert x['llm_models']==['modelA']


def test_analyze_mae_zero():
    assert analyze(demo_rows())['dimensions']['sentiment']['models']['modelA']['mean_absolute_deviation_from_human_item_mean']==0


def test_analyze_icc():
    assert analyze(demo_rows())['dimensions']['sentiment']['models']['modelA']['temporal_consistency_icc3_1']['icc3_1']==pytest.approx(1)


def test_load_csv(tmp_path):
    p=tmp_path/'real.csv'; write_csv(p,demo_rows())
    assert len(load_normalized_csv(p))==36


@pytest.mark.parametrize('column', ['item_id','annotator_id','source','model','dimension','round','score'])
def test_empty_fields_rejected(tmp_path,column):
    x=demo_rows(); x[0][column]=''
    p=tmp_path/'bad.csv';write_csv(p,x)
    with pytest.raises(ValueError,match='Missing field'):load_normalized_csv(p)


@pytest.mark.parametrize('score', ['0','6','3.2','abc'])
def test_invalid_score_rejected(tmp_path,score):
    x=demo_rows();x[0]['score']=score
    p=tmp_path/'bad.csv';write_csv(p,x)
    with pytest.raises(ValueError):load_normalized_csv(p)


def test_invalid_dimension_rejected(tmp_path):
    x=demo_rows();x[0]['dimension']='empathy'
    p=tmp_path/'bad.csv';write_csv(p,x)
    with pytest.raises(ValueError,match='Invalid dimension'):load_normalized_csv(p)


def test_duplicate_rejected(tmp_path):
    x=demo_rows();x.append(dict(x[0]))
    p=tmp_path/'bad.csv';write_csv(p,x)
    with pytest.raises(ValueError,match='Duplicate annotation'):load_normalized_csv(p)


def test_human_round_not_one_rejected(tmp_path):
    x=demo_rows();x[0]['round']=2
    p=tmp_path/'bad.csv';write_csv(p,x)
    with pytest.raises(ValueError,match='Human rows'):load_normalized_csv(p)


def test_no_data_rejected(tmp_path):
    p=tmp_path/'empty.csv';write_csv(p,[])
    with pytest.raises(ValueError,match='Empty normalized'):load_normalized_csv(p)


def test_hash(tmp_path):
    p=tmp_path/'x';p.write_bytes(b'abc')
    assert sha256_file(p)=='ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'


def test_mixed_model_repeat_not_pooled():
    x=demo_rows();x.append(dict(item_id='1',annotator_id='modelB',source='llm',model='modelA',dimension='sentiment',round=1,score=2))
    with pytest.raises(ValueError,match='Multiple rows'):analyze(x)


def test_source_case_normalization(tmp_path):
    x=demo_rows(); x[0]['source']='HUMAN'
    p=tmp_path/'ok.csv';write_csv(p,x)
    assert load_normalized_csv(p)[0]['source']=='human'
