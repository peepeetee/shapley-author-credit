import re, sys
pre = open(sys.argv[1]).read()
src = "".join(open(p).read() for p in sys.argv[2:])
nums = sorted(set(re.findall(r"(?<![\d.])[-+]?\d+\.\d+(?![\d])", pre)))
srcn = set(re.findall(r"(?<![\d.])\d+\.\d+(?![\d])", src))
missing = [n for n in nums if n.lstrip("+-") not in srcn]
print("numbers in the preface:", len(nums), "; not found in the sources:", missing)
