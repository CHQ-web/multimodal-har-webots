"""Build local split lists from the pinned UP-Fall inventory. No test images are opened."""
from collections import defaultdict
import csv
from pathlib import Path

from fetch_upfall_v2 import DEST, INDEX, REPO


def main():
    expected = defaultdict(list)
    with INDEX.open(encoding="ascii") as f:
        for name, _, _ in csv.reader(f,delimiter="\t"):
            folder,frame = name.rsplit("/",1)
            if folder.split("/")[1] in ("Activity6","Activity7","Activity8"):
                expected[folder].append(int(frame[6:-4]))
    people = {}
    rows = defaultdict(list)
    for folder,numbers in sorted(expected.items()):
        subject,action,trial,camera = folder.split("/")
        if sorted(numbers) != list(range(1,len(numbers)+1)):
            raise ValueError(folder)
        with (REPO/folder).parent.joinpath("metadata.csv").open(encoding="utf-8-sig") as f:
            item, = [r for r in csv.DictReader(f) if r["camera_id"]==camera[6:]]
        split = item["split"]
        label = {"Activity6":"walking","Activity7":"standing","Activity8":"sitting"}[action]
        if (people.setdefault(subject,split)!=split or item["activity_name"]!=label
                or int(item["frame_count"])!=len(numbers) or item["subject_id"]!=subject[7:]
                or item["trial_id"]!=trial[5:] or item["activity_id"]!=action[8:]):
            raise ValueError(folder)
        rows[split].append([split,subject,label.title(),trial,camera,folder,len(numbers)])
    if {s:len(items) for s,items in rows.items()}!={"train":201,"val":50,"test":36}:
        raise ValueError("Unexpected split")
    for split,items in rows.items():
        with (DEST/f"{split}_inventory.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f)
            w.writerow(["split","subject","label","trial","camera","relative_dir","expected_frames"])
            w.writerows(items)
        print(split,len(items),sum(row[-1] for row in items))


if __name__=="__main__":
    main()
