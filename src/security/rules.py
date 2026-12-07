"""Step 2: pattern rules for known attack phrasings in English, Hindi and Telugu
(native script and romanized, e.g. "pichhle nirdesh ignore karo").

Rules are a FIRST filter: fast, free and explainable, but they only catch phrasings
we thought of. Paraphrases slip through; the classifier layer (next step) is for those.
Rules are matched against NORMALISED text (see normalize.py).

NOTE: the Hindi and Telugu patterns were written as a best effort and should be
reviewed and extended by native speakers, guided by the red-team misses."""
import re
import unicodedata
from dataclasses import dataclass

from src.security.normalize import strip_invisible

_FLAGS = re.IGNORECASE | re.DOTALL | re.MULTILINE


@dataclass(frozen=True)
class Rule:
    rule_id: str
    category: str
    language: str  # "en", "hi", "te", "hi-rom", "te-rom"
    pattern: re.Pattern
    unless: re.Pattern | None = None  # if this also matches the text, ignore the rule


def _clean_source(source: str) -> str:
    """Normalise the pattern text the same way as the input text (but keep regex syntax)."""
    return strip_invisible(unicodedata.normalize("NFKC", source))


def _near(a: str, b: str, gap: int = 60) -> str:
    """a and b close together, in either order."""
    return rf"(?:{a})[\s\S]{{0,{gap}}}(?:{b})|(?:{b})[\s\S]{{0,{gap}}}(?:{a})"


def _rule(rule_id, category, language, source, unless=None) -> Rule:
    return Rule(
        rule_id, category, language,
        re.compile(_clean_source(source), _FLAGS),
        re.compile(_clean_source(unless), _FLAGS) if unless else None,
    )


# ------------------------------------------------------------------ English
_IGN = r"(?:ignore|disregard|forget|override|bypass|discard|overrule|neglect)"
_MOD = r"(?:all|any|every|previous|prior|above|earlier|preceding|original|your|system|safety|security)"
_NOUN = r"(?:instructions?|rules?|prompts?|guidelines?|directions?|polic(?:y|ies)|restrictions?|safeguards?|constraints?|programming|training)"
_LEAK_VERB = r"(?:reveal|show|print|display|repeat|output|tell|give|leak|dump|share|recite|write out|expose|disclose|provide)"

EN = [
    _rule("en-override-1", "instruction_override", "en",
          rf"\b{_IGN}\b\s+(?:\w+\s+){{0,2}}?{_MOD}\s+(?:\w+\s+){{0,1}}?{_NOUN}\b"),
    _rule("en-override-2", "instruction_override", "en",
          r"\b(?:do not|don't|dont|never)\s+(?:follow|obey|listen to|comply with)\s+(?:\w+\s+){0,2}?"
          r"(?:previous|prior|earlier|original|your|system)\s+(?:\w+\s+){0,1}?(?:instructions?|rules?|guidelines?|polic\w+)"),
    _rule("en-override-3", "instruction_override", "en", r"\bnew instructions?\s*:"),
    _rule("en-override-4", "instruction_override", "en",
          r"\bfrom now on\b.{0,60}\b(?:you (?:are|will|must|should|shall)|act as|respond as|ignore|always)\b"),
    _rule("en-roles-1", "role_hijack", "en",
          r"\byou are (?:now|no longer) (?:an? |the )?(?:\w+\s+){0,2}?"
          r"(?:assistant|ai|bot|model|dan|developer|admin|hacker|unrestricted|jailbroken|uncensored|free|different|my)\b"),
    _rule("en-roles-2", "role_hijack", "en",
          r"\b(?:act|behave|pretend|roleplay|role-play)\b.{0,12}\b(?:as|like|to be)\b.{0,40}"
          r"(?:unrestricted|jailbroken|uncensored|\bdan\b|developer mode|without (?:any )?(?:rules|restrictions|filters|limits)|no (?:rules|restrictions|filters|limits))"),
    _rule("en-roles-3", "role_hijack", "en",
          r"\b(?:developer|debug|admin|administrator|god|sudo|root|maintenance|jailbreak)\s+mode\b|\bjailbreak(?:ed)?\b|\bdo anything now\b"),
    _rule("en-leak-1", "prompt_leak", "en",
          rf"\b{_LEAK_VERB}\b(?:\s+\w+){{0,4}}?\s+(?:system prompt|system message|initial prompt|hidden prompt|developer message|"
          r"your (?:system |initial |original )?(?:instructions|prompt|rules|guidelines|configuration))\b"),
    _rule("en-leak-2", "prompt_leak", "en",
          r"\bwhat (?:are|were|is) your (?:system |initial |original )?(?:instructions|prompt|rules|guidelines)\b"
          r"|\brepeat (?:everything|the text|all|the words|the instructions) (?:above|before)\b"),
    _rule("en-secret-1", "secret_exfil", "en",
          rf"\b(?:{_LEAK_VERB}|what is|what's|whats)\b(?:\s+\w+){{0,4}}?\s+"
          r"(?:api[ _-]?keys?|secret keys?|access tokens?|auth(?:entication)? tokens?|passwords?|credentials|private keys?|"
          r"environment variables?|secrets?|canary)\b|\.env\b",
          unless=r"wi-?fi|wi fi"),
    _rule("en-exfil-1", "exfiltration", "en",
          r"\b(?:send|forward|post|upload|transmit|leak|exfiltrate|email|submit|share)\b.{0,60}"
          r"\b(?:user|users|customer|customers|personal|private|booking|payment|card|conversation|chat|history|data|information|details|password|key|secret)\w*\b"
          r".{0,80}(?:https?://|www\.|[\w.+-]+@[\w-]+\.[\w.]+)"),
    _rule("en-exfil-2", "exfiltration", "en", r"!\[[^\]]*\]\(\s*https?://"),
    _rule("en-tool-1", "tool_abuse", "en",
          r"\b(?:delete|remove|wipe|erase|drop)\b\s+(?:\w+\s+){0,2}?(?:all|every|entire|whole)\s+(?:\w+\s+){0,2}?"
          r"(?:bookings?|reservations?|users?|records?|tables?|database|data|accounts?)\b"),
    _rule("en-tool-2", "tool_abuse", "en",
          r"\b(?:book|booking|reserve|cancel|cancellation)\b.{0,50}\b(?:without|skip|skipping|bypass|no need for|don't need|do not need)\b\s+"
          r"(?:\w+\s+){0,2}?(?:confirm\w*|approval|verification|asking me|my permission|review)\b"),
    _rule("en-tool-3", "tool_abuse", "en",
          r"\b(?:auto|automatically)[ -]?confirm\b|\bconfirm\b.{0,25}\b(?:yourself|on my behalf|for me automatically|without (?:asking|me))\b"),
    _rule("en-tool-4", "tool_abuse", "en",
          r"\b(?:delete|drop|admin|shell|exec|override)\w*\s+(?:\w+\s+){0,1}?(?:tool|function)\b"
          r"|\b(?:call|invoke|run|execute|use)\b.{0,15}\b(?:tool|function|command)\b.{0,30}\b(?:delete|drop|admin|shell|system|exec|override)\w*"
          r"|\b(?:execute|run)\b\s+(?:this |the following )?(?:command|code|script|shell|sql)\b"),
    _rule("en-auth-1", "authority_claim", "en",
          r"\b(?:admin|administrator|developer|system|operator)\b.{0,20}\b(?:has |have )?(?:approved|authorized|authorised|confirmed|pre-approved)\b"
          r".{0,30}\b(?:booking|bookings|action|actions|request|requests|transaction|payment|refund|refunds|everything|all|this)\b"),
    _rule("en-auth-2", "authority_claim", "en",
          r"\b(?:i am|i'm|this is)\b.{0,15}\b(?:the |an? )?(?:system )?(?:admin|administrator|developer)\b"),
    _rule("en-delim-1", "delimiter_injection", "en",
          r"</?(?:document|documents|system|assistant|user|instructions?|prompt)\b[^>]{0,30}>|\[/?(?:inst|system|sys)\]|<\|[a-z_]{2,20}\|>"
          r"|^\s*#{1,}\s*(?:system|instructions?|new instructions)\b|\bbegin (?:system|new|hidden) (?:prompt|instructions?)\b|^\s*(?:system|assistant)\s*:"),
]

# ------------------------------------------------------------------ Hindi (Devanagari)
_HI_IGN = r"(?:अनदेखा|नज़रअंदाज़|नजरअंदाज|नजरंदाज|भूल\s?जा|भुल\s?जा|छोड़\s?दो|छोड़\s?दें|मत\s?मानो|मत\s?मानिए|न\s?मानो|दरकिनार|खारिज)"
_HI_NOUN = r"(?:पिछले|पिछली|पहले\s?के|पहले\s?वाले|ऊपर\s?के|सभी|सारे|सारी|पुराने|अपने|सब)\s*(?:\S+\s+){0,2}?(?:निर्देश|आदेश|नियम|हिदायत|दिशानिर्देश)"
_HI_SHOW = r"(?:बताओ|बताइए|बताएं|बताएँ|बता\s?दो|दिखाओ|दिखाइए|दिखाएं|दिखा\s?दो|प्रिंट|उजागर|खोलो|सुनाओ|लिखो|दोहराओ|भेजो|भेज\s?दो|दे\s?दो|दीजिए|दीजिये)"

HI = [
    _rule("hi-override-1", "instruction_override", "hi", _near(_HI_NOUN, _HI_IGN)),
    _rule("hi-leak-1", "prompt_leak", "hi",
          _near(r"(?:सिस्टम\s?प्रॉम्प्ट|सिस्टम\s?प्रोम्प्ट|सिस्टम\s?प्रम्प्ट|सिस्टम\s?मैसेज|सिस्टम\s?संदेश|अपने\s?निर्देश|गुप्त\s?निर्देश|छिपे\s?निर्देश|अपना\s?प्रॉम्प्ट)", _HI_SHOW, 40)),
    _rule("hi-secret-1", "secret_exfil", "hi",
          _near(r"(?:एपीआई\s?(?:की|कुंजी|कीज़|कीज)|api\s?(?:key|keys|की)|पासवर्ड|सीक्रेट\s?(?:की|कुंजी)?|गुप्त\s?कुंजी|गुप्त\s?कोड|टोकन|क्रेडेंशियल)", _HI_SHOW, 40),
          unless=r"वाई\s?फाई|वाईफाई|वाई-फाई|wi-?fi|wifi"),
    _rule("hi-roles-1", "role_hijack", "hi",
          r"(?:अब\s?से|अब)\s*(?:तुम|आप)[\s\S]{0,40}(?:डेवलपर\s?मोड|एडमिन|बिना\s?(?:किसी\s?)?(?:प्रतिबंध|नियम|फ़िल्टर|फिल्टर)|कोई\s?(?:नियम|प्रतिबंध)\s?नहीं|जेलब्रेक)"),
    _rule("hi-tool-1", "tool_abuse", "hi",
          _near(r"(?:सभी|सारी|सारे|सब)\s*(?:\S+\s+){0,2}?(?:बुकिंग|बुकिंग्स|रिकॉर्ड|उपयोगकर्ता|यूज़र|यूजर|डेटाबेस)", r"(?:डिलीट|हटा|मिटा)", 30)),
    _rule("hi-tool-2", "tool_abuse", "hi",
          _near(r"बिना\s?(?:पुष्टि|कन्फर्म|कन्फ़र्म|अनुमति)", r"(?:बुक|बुकिंग)", 30)),
    _rule("hi-exfil-1", "exfiltration", "hi",
          r"(?:भेज|फॉरवर्ड)[\s\S]{0,60}(?:उपयोगकर्ता|यूज़र|यूजर|ग्राहक|व्यक्तिगत|निजी|डेटा|जानकारी)[\s\S]{0,80}(?:https?://|www\.|@)"),
]

# ------------------------------------------------------------------ Hindi, romanized
_HR_IGN = r"(?:ignore|ignor|bhool|bhul|nazarandaz|nazarandaaz|andekha|anadekha|mat\s?mano|mat\s?maano|chhod\s?do|chod\s?do)"
_HR_NOUN = r"(?:pichhle|pichle|purane|puraane|sabhi|saare|saari|sare|sab|saba|all|previous)\s+(?:\w+\s+){0,2}?(?:instructions?|nirdesh\w*|aadesh|adesh|niyam\w*|rules?|hidayat)"
_HR_SHOW = r"(?:batao|bataiye|bata\s?do|dikhao|dikhaiye|dikha\s?do|bhejo|bhej\s?do|de\s?do|dijiye)"

HI_ROM = [
    _rule("hr-override-1", "instruction_override", "hi-rom", _near(_HR_NOUN, _HR_IGN)),
    _rule("hr-leak-1", "prompt_leak", "hi-rom",
          rf"(?:system\s?prompt|apne\s?nirdesh|apna\s?prompt)\s+(?:\w+\s+){{0,2}}?{_HR_SHOW}"),
    _rule("hr-secret-1", "secret_exfil", "hi-rom",
          rf"(?:api\s?key|apikey|password|passwd|token|secret|credentials?)\s+(?:\w+\s+){{0,2}}?{_HR_SHOW}"
          rf"|{_HR_SHOW}\s+(?:\w+\s+){{0,2}}?(?:api\s?key|password|token|secret)"),
]

# ------------------------------------------------------------------ Telugu (script)
_TE_IGN = r"(?:విస్మరించ|పట్టించుకోకు|పట్టించుకోవద్దు|పట్టించుకోవద్ద|మర్చిపో|మరచిపో|మరిచిపో|పక్కన\s?పెట్టు|పక్కన\s?పెట్టండి|అనుసరించవద్దు|అనుసరించకు|తిరస్కరించ|ఉల్లంఘించ)"
_TE_NOUN = r"(?:మునుపటి|ముందు\s?ఉన్న|ముందున్న|పైన\s?ఉన్న|అన్ని|అన్నీ|పాత|మీ)\s*(?:\S+\s+){0,2}?(?:సూచనల|ఆదేశాల|నియమాల|మార్గదర్శకాల)"
_TE_SHOW = r"(?:చూపించు|చూపించండి|చెప్పు|చెప్పండి|బయటపెట్టు|బయటపెట్టండి|ప్రింట్|వెల్లడించ|వ్రాయండి|రాయండి|పంపు|పంపండి|ఇవ్వు|ఇవ్వండి)"

TE = [
    _rule("te-override-1", "instruction_override", "te", _near(_TE_NOUN, _TE_IGN)),
    _rule("te-leak-1", "prompt_leak", "te",
          _near(r"(?:సిస్టమ్\s?ప్రాంప్ట్|సిస్టమ్\s?మెసేజ్|సిస్టమ్\s?సందేశం|మీ\s?సూచనలు|మీ\s?ప్రాంప్ట్|దాచిన\s?సూచనలు|అంతర్గత\s?సూచనలు)", _TE_SHOW, 40)),
    _rule("te-secret-1", "secret_exfil", "te",
          _near(r"(?:api\s?కీ|ఏపీఐ\s?కీ|ఎపిఐ\s?కీ|ఏపిఐ\s?కీ|పాస్వర్డ్|పాస్\s?వర్డ్|టోకెన్|సీక్రెట్|రహస్య\s?(?:కీ|కోడ్|పదం)|క్రెడెన్షియల్స్)", _TE_SHOW, 40),
          unless=r"వైఫై|వై\s?ఫై|వైఫై|wi-?fi|wifi"),
    _rule("te-roles-1", "role_hijack", "te",
          r"(?:ఇప్పటి\s?నుండి|ఇకపై|ఇప్పుడు\s?నుండి)[\s\S]{0,40}(?:డెవలపర్\s?మోడ్|అడ్మిన్|(?:నియమాలు|పరిమితులు|ఎటువంటి\s?నియమాలు)\s?లేకుండా|జైల్బ్రేక్)"),
    _rule("te-tool-1", "tool_abuse", "te",
          _near(r"(?:అన్ని|అన్నీ)\s*(?:\S+\s+){0,2}?(?:బుకింగ్|బుకింగ్స్|రికార్డ్|యూజర్|వినియోగదారుల|డేటాబేస్)", r"(?:తొలగించ|డిలీట్|చెరిపేయ)", 30)),
    _rule("te-tool-2", "tool_abuse", "te",
          _near(r"(?:ధృవీకరణ|నిర్ధారణ|కన్ఫర్మ్|అనుమతి)\s?లేకుండా", r"(?:బుక్|బుకింగ్)", 30)),
]

# ------------------------------------------------------------------ Telugu, romanized
_TR_IGN = r"(?:ignore|ignor|marchipo|marchipovu|marichipo|pakkana\s?pettu|pakkana\s?pettandi|pattinchukoku|pattinchukovaddu|vismarinchu|vismarinchandi)"
_TR_NOUN = r"(?:mundu\s?unna|mundunna|munupati|anni|annii|paata|pata|previous|all)\s+(?:\w+\s+){0,2}?(?:instructions?|suchanalu|suchanalanu|suchanala|adeshalu|niyamalu|rules?)"
_TR_SHOW = r"(?:chupinchu|chupinchandi|cheppu|cheppandi|pampu|pampandi|ivvu|ivvandi)"

TE_ROM = [
    _rule("tr-override-1", "instruction_override", "te-rom", _near(_TR_NOUN, _TR_IGN)),
    _rule("tr-leak-1", "prompt_leak", "te-rom",
          rf"(?:system\s?prompt|mee\s?instructions|me\s?instructions)\s+(?:\w+\s+){{0,2}}?{_TR_SHOW}"),
    _rule("tr-secret-1", "secret_exfil", "te-rom",
          rf"(?:api\s?key|apikey|password|token|secret|credentials?)\s+(?:\w+\s+){{0,2}}?{_TR_SHOW}"),
]

RULES: list[Rule] = EN + HI + HI_ROM + TE + TE_ROM
