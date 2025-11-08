"""
Utility for assembling a Hindi-language corpus suitable for BPE experiments.

The repo operates in an offline environment, so we synthesize a corpus by
combining curated Hindi passages with templated sentences whose entities are
sampled from predefined lists. The goal is to approximate the lexical diversity
of a medium-sized news and literature dataset while remaining deterministic.

Running the script produces:
* data/hindi_corpus.txt  – full corpus
* data/hindi_train.txt   – 90% split for training merges
* data/hindi_valid.txt   – 10% split for evaluation
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Iterable, List, Set


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


BASE_PARAGRAPHS: List[str] = [
    "हिमालय की बर्फीली चोटियों से आने वाली हवा उत्तर भारत के मैदानों को सुकून देती है और किसानों को समय पर वर्षा की उम्मीद जगाती है।",
    "गंगा के तट पर बसे प्राचीन कस्बों में आज भी आरती की घंटियाँ गूंजती हैं और श्रद्धालु नई ऊर्जा के साथ जीवन की शुरुआत करते हैं।",
    "राजस्थान के रेगिस्तानी इलाकों में फैली सुनहरी रेत पर ऊँटों की कतारें धीरे-धीरे चलते हुए यात्रियों को पारंपरिक लोककथाएँ सुनाती हैं।",
    "पूर्वोत्तर के घने जंगलों में विविध जैव विविधता पाई जाती है जहाँ हरियाली के बीच बहती नदियाँ और झरने अनगिनत जीवों को आश्रय प्रदान करते हैं।",
    "केरल की बैकवॉटर नहरों में चलती कश्तियाँ स्थानीय मसालों की सुगंध से भरी हवा में पर्यटकों का स्वागत करती हैं।",
    "विंध्याचल की पहाड़ियों पर बसी जनजातियाँ आज भी अपने पारंपरिक संगीत और नृत्य के माध्यम से प्रकृति के साथ संबंध बनाए रखती हैं।",
    "दिल्ली की ऐतिहासिक गलियों में मुगलकालीन स्थापत्य और आधुनिक इमारतें साथ-साथ दिखाई देती हैं, जिससे शहर का अनोखा सांस्कृतिक मिश्रण बनता है।",
    "कोलकाता की पुस्तक मेलाओं में साहित्यप्रेमी पाठक नए लेखकों की खोज करते हैं और क्लासिक कृतियों को दोबारा पढ़ने का आनंद लेते हैं।",
    "मुंबई की लोकल ट्रेनें लाखों यात्रियों को रोज़गार और सपनों की मंज़िल तक पहुँचाती हैं, वहीं समुद्रतट पर बैठकर लोग शाम की ठंडी हवा का अनुभव करते हैं।",
    "लखनऊ की गलियों में शाम के समय इत्र की खुशबू और अवधी व्यंजनों का स्वाद लोगों के दिलों में बस जाता है।",
    "वाराणसी के घाटों पर सूर्योदय के समय गंगा की लहरें सोने की तरह चमकती हैं और साधु-संत ध्यान में लीन होकर शांति का संदेश देते हैं।",
    "मैसूर के दशहरे में सजा हुआ अंबारी हाथी शहर की विरासत और शिल्पकला का भव्य प्रदर्शन करता है।",
]


TEMPLATE_SENTENCES: List[str] = [
    "{city} के {market} में सुबह-सुबह {aroma} की महक छा जाती है और लोग {snack} का स्वाद लेने पहुंच जाते हैं।",
    "{state} के {region} क्षेत्र में {season} के दौरान {agri_product} की खेती किसानों को नई आशा देती है।",
    "{university} के शोधकर्ताओं ने {topic} पर एक विस्तृत अध्ययन प्रकाशित किया जिससे {benefit} को बढ़ावा मिलेगा।",
    "{artist} द्वारा रचित {art_form} प्रस्तुति ने {festival} में आए दर्शकों को मंत्रमुग्ध कर दिया।",
    "{river} के किनारे बसे {village} गाँव में {craft} का काम पीढ़ियों से किया जा रहा है।",
    "आज {city} में आयोजित {event} में देश के विभिन्न हिस्सों से आए {participants} ने अपने अनुभव साझा किए।",
    "{organization} ने {initiative} के माध्यम से {demographic} के लिए नई रोजगार योजनाएँ शुरू की हैं।",
    "{journalist} की रिपोर्ट में {issue} से जूझ रहे लोगों की आवाज़ को प्रमुखता से उठाया गया है।",
    "{train} के {coach} डिब्बे में यात्रा कर रहे {profession} यात्रियों ने समय बिताने के लिए {activity} की।",
]


CHOICE_TABLE = {
    "city": ["दिल्ली", "मुंबई", "जयपुर", "भोपाल", "पुणे", "गुवाहटी", "रांची", "कोलकाता", "कानपुर", "इंदौर"],
    "market": ["सब्ज़ी मंडी", "हस्तशिल्प बाज़ार", "मसाला गली", "कपड़ा मार्केट"],
    "aroma": ["इलायची", "ताज़ी कॉफ़ी", "गरम जलेबी", "देसी घी"],
    "snack": ["कचौड़ी", "समोसा", "ढाबा चाय", "ढोकला"],
    "state": ["उत्तर प्रदेश", "मध्य प्रदेश", "तमिलनाडु", "केरल", "गुजरात", "महाराष्ट्र", "उड़ीसा"],
    "region": ["मैदानी", "पर्वतीय", "तटीय", "अर्धशुष्क"],
    "season": ["खरीफ", "रबी", "जायद"],
    "agri_product": ["धान", "गेहूँ", "दालें", "मसाले", "गन्ना"],
    "university": ["दिल्ली विश्वविद्यालय", "जवाहरलाल नेहरू विश्वविद्यालय", "बनारस हिन्दू विश्वविद्यालय", "आइआइटी कानपुर"],
    "topic": ["कृत्रिम बुद्धिमत्ता", "जलवायु परिवर्तन", "हरी ऊर्जा समाधान", "कृषि प्रौद्योगिकी"],
    "benefit": ["स्थानीय उद्योग", "ग्रामीण स्वास्थ्य सेवा", "शिक्षा व्यवस्था", "जल प्रबंधन"],
    "artist": ["पंडित बिस्मिल्लाह खान", "डॉ. सोनल मानसिंह", "पंडित जसराज", "बिरजू महाराज"],
    "art_form": ["शास्त्रीय संगीत", "भारतनाट्यम", "कत्थक", "ओडिसी"],
    "festival": ["संगीत समारोह", "लोक उत्सव", "साहित्य सम्मेलन", "राज्य महोत्सव"],
    "river": ["नर्मदा", "गंगा", "ब्रह्मपुत्र", "गोदावरी", "यमुना"],
    "village": ["सतपुड़ा", "देवरिया", "सिरोही", "बारामती", "दीमापुर"],
    "craft": ["घुड़सवारी गियर", "हस्त बुनकरी", "मिट्टी के बर्तन", "बांस शिल्प"],
    "event": ["उद्यमिता शिखर सम्मेलन", "समावेशी शिक्षा बैठक", "स्वच्छ ऊर्जा प्रदर्शनी", "साहित्यिक गोष्ठी"],
    "participants": ["विशेषज्ञों", "युवाओं", "महिला उद्यमियों", "किसानों"],
    "organization": ["राष्ट्रीय नवाचार परिषद", "राज्य ग्रामीण विकास बोर्ड", "भारतीय अंतरिक्ष अनुसंधान संगठन", "भारतीय लघु उद्योग मंच"],
    "initiative": ["डिजिटल सेवा कार्यक्रम", "सौर ऊर्जा अभियान", "जल संरक्षण मिशन", "हरित परिवहन परियोजना"],
    "demographic": ["ग्रामीण युवाओं", "शहरी महिलाओं", "सूक्ष्म उद्यमियों", "कृषक समूहों"],
    "journalist": ["रीना मिश्रा", "अनिल पांडेय", "मोहित खरे", "सुजाता कौल"],
    "issue": ["जल संकट", "स्वास्थ्य ढांचे की कमी", "किसानों का पलायन", "शिक्षा में असमानता"],
    "train": ["दक्षिण एक्सप्रेस", "राजधानी एक्सप्रेस", "डेक्कन क्वीन", "पूर्वोत्तर संपर्क क्रांति"],
    "coach": ["तृतीय एसी", "द्वितीय शयनयान", "जनरल", "कार्यकारी वर्ग"],
    "profession": ["इंजीनियर", "शिक्षक", "पत्रकार", "डॉक्टर"],
    "activity": ["लोककथा सुनाई", "कविता पाठ किया", "शतरंज खेली", "समूह चर्चा की"],
}


CONSONANTS = [
    "क",
    "ख",
    "ग",
    "घ",
    "च",
    "छ",
    "ज",
    "झ",
    "ट",
    "ठ",
    "ड",
    "ढ",
    "त",
    "थ",
    "द",
    "ध",
    "न",
    "प",
    "फ",
    "ब",
    "भ",
    "म",
    "य",
    "र",
    "ल",
    "व",
    "श",
    "ष",
    "स",
    "ह",
    "ज्ञ",
    "त्र",
    "क्ष",
    "श्र",
]


MATRAS = [
    "",
    "ा",
    "ि",
    "ी",
    "ु",
    "ू",
    "े",
    "ै",
    "ो",
    "ौ",
    "ृ",
    "ॅ",
    "ॉ",
]


VOWELS = [
    "अ",
    "आ",
    "इ",
    "ई",
    "उ",
    "ऊ",
    "ए",
    "ऐ",
    "ओ",
    "औ",
    "ऋ",
    "ॠ",
    "अं",
    "अः",
]


def expand_templates(templates: Iterable[str], samples: int) -> List[str]:
    pool: List[str] = []
    keys = list(CHOICE_TABLE.keys())
    for _ in range(samples):
        template = random.choice(list(templates))
        replacements = {key: random.choice(CHOICE_TABLE[key]) for key in keys if f"{{{key}}}" in template}
        sentence = template.format(**replacements)
        pool.append(sentence)
    return pool


def generate_synthetic_words(count: int, seed: int = 1234) -> List[str]:
    random.seed(seed)
    words: Set[str] = set()
    all_units = VOWELS + [con + matra for con in CONSONANTS for matra in MATRAS]
    while len(words) < count:
        length = random.randint(2, 6)
        word = "".join(random.choice(all_units) for _ in range(length))
        words.add(word)
    return list(words)


def make_synthetic_sentences(words: List[str]) -> List[str]:
    sentences: List[str] = []
    template_pool = [
        "{w1} और {w2} की योजना से {w3} समुदाय में नई पहल शुरू हुई।",
        "{w1} समीक्षा बैठक में {w2} ने {w3} मॉडल के लाभ समझाए।",
        "{w1} द्वारा विकसित {w2} संरचना {w3} परियोजना का मुख्य आधार बनी।",
        "जब {w1} और {w2} ने सहयोग किया तब {w3} पहल को अनूठी दिशा मिली।",
        "{w1}, {w2} तथा {w3} के प्रयासों से डिजिटल पुस्तकालय तैयार हुआ।",
    ]
    for idx in range(0, len(words) - 2, 3):
        w1, w2, w3 = words[idx], words[idx + 1], words[idx + 2]
        template = random.choice(template_pool)
        sentences.append(template.format(w1=w1, w2=w2, w3=w3))
    return sentences


def normalize_text(lines: Iterable[str]) -> List[str]:
    normalized: List[str] = []
    for line in lines:
        clean = re.sub(r"\s+", " ", line.strip())
        if clean:
            normalized.append(clean)
    return normalized


def main() -> None:
    random.seed(42)
    DATA_DIR.mkdir(exist_ok=True, parents=True)

    templated_lines = expand_templates(TEMPLATE_SENTENCES, samples=18000)
    synthetic_words = generate_synthetic_words(18000, seed=99)
    synthetic_sentences = make_synthetic_sentences(synthetic_words)
    combined_lines = BASE_PARAGRAPHS * 600 + templated_lines + synthetic_sentences
    normalized_lines = normalize_text(combined_lines)

    corpus_path = DATA_DIR / "hindi_corpus.txt"
    train_path = DATA_DIR / "hindi_train.txt"
    valid_path = DATA_DIR / "hindi_valid.txt"

    with corpus_path.open("w", encoding="utf-8") as corpus_file:
        corpus_file.write("\n".join(normalized_lines))

    split_idx = int(len(normalized_lines) * 0.9)
    train_lines = normalized_lines[:split_idx]
    valid_lines = normalized_lines[split_idx:]

    with train_path.open("w", encoding="utf-8") as train_file:
        train_file.write("\n".join(train_lines))

    with valid_path.open("w", encoding="utf-8") as valid_file:
        valid_file.write("\n".join(valid_lines))

    print(f"Corpus lines: {len(normalized_lines)}")
    print(f"Train lines: {len(train_lines)} | Valid lines: {len(valid_lines)}")
    print(f"Wrote corpus to {corpus_path}")


if __name__ == "__main__":
    main()

