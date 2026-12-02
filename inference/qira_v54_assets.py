"""Stage the official VG images corresponding to Visual7W Telling candidates."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

import qira_v3_new_data as vg
from qira_v52_intake import CHOICE_LABEL,LIST_SHORTHAND,valid_text
from qira_v52_stats import write

ROOT=Path("formal/rank_v54")
INTAKE=ROOT/"intake"


def valid(row):
    return (not any(x.startswith("coco:") for x in row["upstream_ids"])
            and vg.eligible_text(row) and valid_text(row["question"],*row["options"])
            and not any(CHOICE_LABEL.fullmatch(x) or LIST_SHORTHAND.search(x) for x in row["options"]))


def download():
    groups={}
    (_,raw),_,missing=vg.official_annotations()
    for row in raw:
        if valid(row):
            groups.setdefault(row["image_id"],row)
    vg.WORK=INTAKE
    waiting=list(groups.values())
    for attempt,threads in enumerate((56,32,20),1):
        failed=[]
        with ThreadPoolExecutor(max_workers=threads) as pool:
            jobs={pool.submit(vg.fetch_photo,row):row for row in waiting}
            for i,job in enumerate(as_completed(jobs),1):
                if job.result() is None:
                    failed.append(jobs[job])
                if i%1000==0:
                    print("staged",attempt,i,len(waiting),"failed",len(failed),flush=True)
        waiting=failed
        if not waiting:
            break
    write(INTAKE/"VG_ASSETS.json",{"status":"STAGED","eligible_images":len(groups),
          "missing_metadata":missing,"unavailable_ids":[r["image_id"] for r in waiting]},locked=True)
    print("ASSETS_READY",len(groups),len(waiting),flush=True)


if __name__=="__main__":
    download()
