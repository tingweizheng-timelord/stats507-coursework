"""

Frozen study constants shared by every pipeline step.

Star ratings are never an input to complaint detection: classifiers see review text only.

"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
FIG = ROOT / "report" / "figures"
RAW_CSV = DATA / "DisneylandReviews.csv"
ELIGIBLE = DATA / "eligible_private.pkl"
MANIFEST = DATA / "annotation_manifest.csv"
REFERENCE = DATA / "reference_labels_llm.csv"

SEED = 507
SOURCE_SHA256 = "e0c905e55634b950739995ee6ed385cf415f2ae3ec7c7fa2ae892fe8f4e4f28a"
MIRROR = ("https://gist.githubusercontent.com/andy-clarke-uofg/"
          "c3f6d96e1416634a82036f8372d6efbc/raw/disneyland_reviews.csv")

ASPECTS = ["wait", "price", "food", "staff", "crowd", "closure"]
DISPLAY = dict(zip(ASPECTS, ["Waiting times", "Prices", "Food", "Staff service",
                             "Crowding", "Closures/maintenance"]))
SHORT = dict(zip(ASPECTS, ["Waiting", "Price", "Food", "Staff", "Crowding", "Closure"]))
PARKS = ["California", "Paris", "Hong Kong"]
PARK_ABBR = dict(zip(PARKS, ["CA", "Paris", "HK"]))
MATCH = dict(zip(PARKS, ["United States", "France", "Hong Kong"]))

MODEL = "facebook/bart-large-mnli"
REVISION = "d7645e127eaf1aefc7862fd59a17a5aa8558b8ce"
MAX_LENGTH = 320
THRESHOLDS = [0.35, 0.5, 0.65, 0.8]
HYPOTHESES = [
    ["The guest complains about long waiting times or queues.",
     "The guest complains about high prices or poor value for money.",
     "The guest complains about the food or dining experience.",
     "The guest complains about rude or unhelpful staff.",
     "The guest complains about excessive crowding.",
     "The guest complains that attractions were closed, broken, or under maintenance."],
    ["Waiting in line was a frustrating part of this visit.",
     "The cost of the visit or purchases was unreasonable.",
     "The guest was dissatisfied with food quality, choice, or dining.",
     "The guest was dissatisfied with employee service.",
     "The park felt uncomfortably overcrowded to the guest.",
     "The guest was dissatisfied with attraction closures or breakdowns."],
]
COLORS = dict(zip(PARKS, ["#0072B2", "#D55E00", "#009E73"]))
