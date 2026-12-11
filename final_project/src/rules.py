# Transparent mention and complaint-cue baselines; no learned probabilities.
import re
import numpy as np
import pandas as pd
from .config import ASPECTS
M = {
 'wait':r'\b(?:queues?|queuing|queueing|lines?|wait(?:ing|ed|s)?|fast\s*pass(?:es)?)\b',
 'price':r'\b(?:prices?|pricing|costs?|expensive|overpriced|pricey|costly|money|value|rip[- ]?off|fees?|afford(?:able)?|cheap)\b',
 'food':r'\b(?:food|meals?|restaurants?|dining|snacks?|lunch|dinner|breakfast|drinks?|menus?|eating|eat)\b',
 'staff':r'\b(?:staff|employees?|cast members?|workers?|service|personnel|attendants?|security)\b',
 'crowd':r'\b(?:crowds?|crowded|crowding|crowdiness|busy|packed|overcrowded|people|capacity)\b',
 'closure':r'\b(?:closed|closures?|maintenance|broken|breakdowns?|broke down|not operating|not working|out of order|shut(?:\s+down)?|refurbishment|renovation)\b'
}
S = {
 'wait':r'\b(?:(?:long|lengthy|huge|endless|ridiculous|insane|excessive)\s+(?:lines?|queues?|waits?|waiting)|(?:wait(?:ed|ing)?|queue(?:d|ing)?)\s+(?:for\s+)?(?:over\s+|more than\s+|almost\s+|about\s+)?(?:[2-9]\s*hours?|an hour|[6-9]0\s*min(?:utes?)?|[1-9]\d{2}\s*min(?:utes?)?)|(?:lines?|queues?|waits?|waiting)\s+(?:were|was|are|is)\s+(?:too\s+)?(?:long|awful|terrible))\b',
 'price':r'\b(?:overpriced|over-priced|pricey|too expensive|very expensive|ridiculously expensive|not worth (?:it|the money|the price)|rip[- ]?off|waste of money|poor value|exorbitant|expensive (?:food|tickets?|drinks?|prices?)|(?:prices?|costs?)\s+(?:were|was|are|is)\s+(?:too |very )?high)\b',
 'food':r'\b(?:(?:bad|awful|terrible|poor|tasteless|inedible|cold|disappointing|mediocre|bland|horrible)\s+(?:food|meals?|dining)|(?:food|meals?)\s+(?:was|were|is)\s+(?:really |very |quite )?(?:bad|poor|awful|terrible|cold|bland|mediocre|disappointing|horrible)|(?:limited|no|very few|poor)\s+(?:food|dining|vegetarian|vegan|meal)\s+(?:options?|choices?|selection))\b',
 'staff':r'\b(?:(?:rude|unhelpful|impolite|unfriendly|disrespectful|aggressive|incompetent|bad)\s+(?:staff|employees?|cast members?|service)|(?:staff|employees?|cast members?|service)\s+(?:was|were|are|is)\s+(?:very |really |quite )?(?:rude|unhelpful|unfriendly|impolite|terrible|awful|poor|bad|horrible))\b',
 'crowd':r'\b(?:overcrowded|over-crowded|too (?:busy|crowded|many people)|way too many people|extremely crowded|packed like sardines|(?:huge|unbearable|massive|ridiculous)\s+crowds?|wall.to.wall people)\b',
 'closure':r'\b(?:(?:rides?|attractions?|shows?|roller coasters?)\s+(?:were|was|are|is|had been)\s+(?:all |still |temporarily |unexpectedly )?(?:closed|broken|not working|shut|under maintenance)|(?:closed|broken|non.operational)\s+(?:rides?|attractions?)|(?:ride|attraction)\s+(?:broke down|breakdown|out of order)|(?:closed|shut)\s+(?:for|due to)\s+(?:maintenance|repairs?|refurbishment))\b'
}
NEG=r'\b(?:bad|awful|terrible|horrible|disappoint\w*|frustrat\w*|poor|unpleasant|unacceptable|ridiculous|annoy\w*|worst|hate\w*|waste\w*|unreasonable|overpriced|unhelpful|rude|too much|too many|too long|not enough|not worth|not good|no good|lack of)\b'
NEGATE=r'\b(?:not|never|no|hardly|isn.t|wasn.t|weren.t|aren.t|don.t|didn.t)\b(?:\W+\w+){0,2}\W*$'
MENTION={k:re.compile(v,re.I) for k,v in M.items()}
STRONG={k:re.compile(v,re.I) for k,v in S.items()}
NEG_RE=re.compile(NEG,re.I)
NEGATE_RE=re.compile(NEGATE,re.I)
CLAUSES=re.compile(r'[.!?;\n]+|\b(?:but|however|although|whereas|except)\b',re.I)
def nonnegated(pattern,text):
    return [m for m in pattern.finditer(text) if not NEGATE_RE.search(text[max(0,m.start()-40):m.start()])]
def classify(text):
    text=text.lower().replace('’',"'")
    clauses=CLAUSES.split(text)
    out={}
    for a in ASPECTS:
        mention=bool(MENTION[a].search(text))
        strong=any(nonnegated(STRONG[a],c) for c in clauses)
        broad=strong
        if mention and not broad:
            for c in clauses:
                m=list(MENTION[a].finditer(c)); n=nonnegated(NEG_RE,c)
                if any(abs(i.start()-j.start())<=55 for i in m for j in n): broad=True; break
        out[f'mention_{a}']=int(mention)
        out[f'rule_{a}']=int(broad)
        out[f'strict_{a}']=int(strong)
        out[f'ambiguous_{a}']=int(mention and not strong)
    return out
def predict(d):
    return pd.DataFrame([classify(t) for t in d.text],index=d.index).assign(review_id=d.review_id)
