"""Gene filter used for the manuscript: genes excluded before IDC fitting (the within-donor test still tests all genes).
MT- (mitochondrially encoded) and cytosolic ribosomal-protein (RPL/RPS) genes."""
import re
EXCLUDE = re.compile(r"^(MT-.*|RP[LS]\d+[ALXY]{0,2}\d*)$")
excluded = lambda symbols: [bool(EXCLUDE.match(str(s))) for s in symbols]
