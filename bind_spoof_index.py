# bind_spoof_index.py
import os, joblib
OUT = r"E:\T2430422\Main Code\features\w2v2aasist_xlsr_qpre_v4"
p = os.path.join(OUT, "vqc_compact_inferpack.joblib")
pack = joblib.load(p)

classes = pack["clf"].classes_.tolist()    # [0, 1]
SPOOF_CLASS_ID = 1                          # ← we confirmed this
pack["classes"] = classes
pack["spoof_class_id"] = SPOOF_CLASS_ID
pack["spoof_index"] = classes.index(SPOOF_CLASS_ID)

joblib.dump(pack, p)
print({"classes": classes, "spoof_index": pack["spoof_index"]})
