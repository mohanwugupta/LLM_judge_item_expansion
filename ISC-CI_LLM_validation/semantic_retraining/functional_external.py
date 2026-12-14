"""Public-source acquisition, kept separate from paid collection infrastructure."""
import argparse
import urllib.request
from leuven_expansion import stage1_collection as io
from . import functional_study as study

REPOSITORY = 'S-J-HAN/InductiveReasoningInLargeLanguageModels'
REVISION = '0888856bbce044dbc3e4d80d644864781952ab24'
FILES = ['LICENSE','README.md','data/README.md',
         'data/experiment_1/README.md','data/experiment_2/README.md',
         'data/experiment_1/aggregated_human_ratings.csv','data/experiment_2/experiment_trials.csv',
         'data/experiment_2/aggregated_human_ratings.csv',
         'data/experiment_2/results/blockwise_split_half_reliabilities_summary.csv',
         'generate_data/e2_generate_model_results.py','generate_data/helpers.py',
         'data/setup/processed/experiment_json/experiment_1.csv',
         'data/setup/processed/experiment_json/experiment_2.csv']


def fetch():
    study.initialize()
    folder = study.OUTPUT/'external_sources/Han2023'
    if study.done(folder):
        return
    records = []
    for name in FILES:
        url = f'https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{name}'
        target = folder/name; target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            payload = urllib.request.urlopen(url, timeout=60).read()
            temporary = target.with_name(target.name+'.tmp'); temporary.write_bytes(payload); temporary.replace(target)
        records.append(dict(path=str(target),url=url,sha256=io.sha(target)))
    io.freeze(folder/'manifest.json', dict(repository=REPOSITORY, revision=REVISION,
        files=records, same_study_archive='https://zenodo.org/records/8393168',
        archive_license='CC-BY-4.0', repository_license='MIT',
        eligibility_precedes_download=io.sha(study.OUTPUT/'source_registry.json'),
        download_is_not_independent_evidence=True))
    study.finish(folder, extra_files=[folder/name for name in FILES])


def fetch_bhatia():
    folder=study.OUTPUT/'external_sources/Bhatia2024'
    if study.done(folder):
        return
    url='https://api.osf.io/v2/nodes/gebqv/files/osfstorage/'; records=[]; pages=[]
    while url:
        response=__import__('json').load(urllib.request.urlopen(url,timeout=60)); pages.append(response)
        for entry in response['data']:
            a=entry['attributes']
            records.append(dict(name=a['name'],size=a['size'],kind=a['kind'],
                sha256=a.get('extra',{}).get('hashes',{}).get('sha256'),
                download=entry['links'].get('download'),id=entry['id']))
        url=response.get('links',{}).get('next')
    io.freeze(folder/'osf_file_inventory.json',dict(pages=pages,files=records,source='https://osf.io/gebqv/'))
    for record in records:
        if record['name']=='code - main.py':
            payload=urllib.request.urlopen(record['download'],timeout=60).read()
            path=folder/'original_main.py.txt'; path.write_bytes(payload)
            if record['sha256'] and io.sha(path)!=record['sha256']:
                raise ValueError('Published OSF checksum mismatch')
    study.finish(folder,executable_code_not_run=True,paid_calls=False,
        original_model_requires_original_FeatureBERT_inventory=True,
        metadata_only_except_inspected_main_source=True)


def fetch_bhatia_tables():
    folder=study.OUTPUT/'external_sources/Bhatia2024_tables'
    if study.done(folder):
        return
    inventory=study.read(study.OUTPUT/'external_sources/Bhatia2024/osf_file_inventory.json')
    sources=[]
    for record in inventory['files']:
        if record['name'] not in ['data - predictive accuracy.xlsx','data - empirical regularities.xlsx','READ ME.txt']:
            continue
        path=folder/record['name']
        if not path.exists():
            path.write_bytes(urllib.request.urlopen(record['download'],timeout=60).read())
        if record['sha256'] and io.sha(path)!=record['sha256']:
            raise ValueError('Published dataset checksum mismatch')
        sources.append(dict(path=str(path),url=record['download'],sha256=io.sha(path)))
    io.freeze(folder/'manifest.json',dict(files=sources,original_workbooks_unchanged=True,
        eligibility_sha256=io.sha(study.OUTPUT/'source_registry.json')))
    study.finish(folder)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bhatia',action='store_true'); parser.add_argument('--bhatia-tables',action='store_true'); args=parser.parse_args()
    if args.bhatia_tables: fetch_bhatia_tables()
    elif args.bhatia: fetch_bhatia()
    else: fetch()
