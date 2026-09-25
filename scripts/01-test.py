# %%
import torch

from soft_metrics.compute import hard_bleu, hard_bleu_expected, soft_bleu
from soft_metrics.utils import tokenize, str_to_tensor, sample_str_distribution

hyp_str = "the doggie runs very fast"
ref_str = "the dog runs very fast"

ref_str = "<p>flutningaverkefnið, vorkapphlaup<br>dagur 1:<br>Tæmdi svefnherbergisskápinn<br>og alla kassana við einn vegginn.<br>Ég er að fara yfir allar eigur mínar. Taka frá lítið hlutfall til að geyma. Hluti með tilfinningalegt gildi. Hluti sem koma að gagni við að hefja nýtt líf. Á þessu stigi veit ég að ég er að velja meira en ég þarf, sennilega meira en ég get borið, en magnið sem ég skil eftir er miklu meira. Ákvörðunin um hvað skuli geyma og hvar eigi að geyma það verður tekin eftir úttektina. „Hrægammar“ fá svo að hirða allt sem eftir er.<br>#flutningar</p> "
hyp_str = "<p>verkefni: flytja út, vorfrísboðhlaup<br>dagur 1:<br>Tæmdi skápinn í aðalsvefnherberginu<br>&amp; innihaldið úr kössunum við einn vegg.<br>Ég er að fara yfir allt dótið mitt. Tek frá lítinn hluta til að halda í. Hlutir með tilfinningagildi. Praktískir hlutir til að púsla saman nýju lífi. Á þessu stigi veit ég að ég er að velja meira en ég þarf, líklega meira en ég get borið; en magnið sem ég skil eftir er miklu meira. Að ákveða hvað á að halda &amp; hvar kemur eftir yfirferðina. Allt hitt verður afhent „hirðendum.“<br>#flytjaR</p>"

hyp_tok = tokenize(hyp_str)
ref_tok = tokenize(ref_str)

hypref_tensor = str_to_tensor(hyp_tok + ref_tok)
hyp_tensor = hypref_tensor[:len(hyp_tok)]
ref_tensor = hypref_tensor[len(hyp_tok):]

print("Soft BLEU:", soft_bleu(hyp_tensor, ref_tensor).item())
print("Hard BLEU:", hard_bleu(hyp_str, ref_str))

print(sample_str_distribution(hyp_tensor))
print("Exp Hard BLEU:", hard_bleu_expected(hyp_tensor, ref_tensor, samples=1))

# %%

from soft_metrics.utils import get_data_raw
import random

data = get_data_raw()

data = [x for x in data if len(x.ref.split()) >= 10]
data = random.Random(0).sample(data, k=10)
item = data[3]

print("REF", item.ref)
print("HYP", item.hyps[0])
