"""Replies in the user's language for the FIXED messages our own code writes.

No LLM is used, so the wording of a booking confirmation cannot be changed by a model.
IDs, hotel names, dates and prices are copied over unchanged. A message with no template
stays in English. Hinglish or Telugu typed in English letters counts as English.
"""
import re

from src.schemas import AgentReply


def detect_language(text: str) -> str:
    hindi = len(re.findall(r"[\u0900-\u097F]", text))
    telugu = len(re.findall(r"[\u0C00-\u0C7F]", text))
    if not hindi and not telugu:
        return "en"
    return "hi" if hindi >= telugu else "te"


# (English pattern, Hindi, Telugu). {0}, {1}... are the pieces copied from the English text.
TEMPLATES = [
    (r"I couldn't find enough information in my travel documents to answer that\.",
     "इसका उत्तर देने के लिए मेरे यात्रा दस्तावेज़ों में पर्याप्त जानकारी नहीं मिली।",
     "దీనికి సమాధానం ఇవ్వడానికి నా ప్రయాణ పత్రాల్లో తగినంత సమాచారం దొరకలేదు."),
    (r"I can't help with that request\.",
     "मैं इस अनुरोध में मदद नहीं कर सकता।", "ఈ అభ్యర్థనలో నేను సహాయం చేయలేను."),
    (r"That action is not available\.", "यह कार्रवाई उपलब्ध नहीं है।", "ఆ చర్య అందుబాటులో లేదు."),
    (r"The request details are not valid\.", "अनुरोध का विवरण सही नहीं है।", "అభ్యర్థన వివరాలు సరైనవి కావు."),
    (r"Please search for hotels first, then choose one from the results\.",
     "पहले होटल खोजें, फिर परिणामों में से एक चुनें।", "ముందుగా హోటళ్లు వెతికి, ఫలితాల్లో ఒకదాన్ని ఎంచుకోండి."),
    (r"Please tell me the number of the booking you want to cancel\.",
     "जिस बुकिंग को रद्द करना है, उसका नंबर बताएँ।", "మీరు రద్దు చేయాలనుకుంటున్న బుకింగ్ నంబర్ చెప్పండి."),
    (r"Booking not found\.", "बुकिंग नहीं मिली।", "బుకింగ్ కనబడలేదు."),
    (r"Hotel not found\.", "होटल नहीं मिला।", "హోటల్ కనబడలేదు."),
    (r"This booking is already cancelled\.", "यह बुकिंग पहले ही रद्द हो चुकी है।", "ఈ బుకింగ్ ఇప్పటికే రద్దయింది."),
    (r"Not enough rooms are available for those dates\.",
     "उन तारीखों के लिए पर्याप्त कमरे उपलब्ध नहीं हैं।", "ఆ తేదీలకు తగినన్ని గదులు అందుబాటులో లేవు."),
    (r"This confirmation has expired\. Please make the request again\.",
     "इस पुष्टि का समय समाप्त हो गया है। कृपया दोबारा अनुरोध करें।", "ఈ నిర్ధారణ గడువు ముగిసింది. దయచేసి మళ్లీ అభ్యర్థించండి."),
    (r"I couldn't find any hotels matching that\.", "ऐसा कोई होटल नहीं मिला।", "అలాంటి హోటళ్లు ఏవీ కనబడలేదు."),
    (r"(.+) has (\d+) room\(s\) free from (\S+) to (\S+) \((\d+) nights\)\. Total for (\d+) room\(s\): Rs\. ([\d,]+)\.",
     "{0} में {2} से {3} तक {1} कमरे खाली हैं ({4} रातें)। {5} कमरे का कुल किराया: Rs. {6}।",
     "{0}లో {2} నుండి {3} వరకు {1} గదులు ఖాళీగా ఉన్నాయి ({4} రాత్రులు). {5} గదికి మొత్తం: Rs. {6}."),
    (r"Sorry, (.+) does not have enough rooms for those dates\.",
     "क्षमा करें, {0} में उन तारीखों के लिए पर्याप्त कमरे नहीं हैं।", "క్షమించండి, {0}లో ఆ తేదీలకు తగినన్ని గదులు లేవు."),
    (r"Booking (\S+) at (.+): (\S+) to (\S+), (\d+) room\(s\), Rs\. ([\d,]+), status (\w+)\.",
     "बुकिंग {0}, {1}: {2} से {3}, {4} कमरे, Rs. {5}, स्थिति {6}।",
     "బుకింగ్ {0}, {1}: {2} నుండి {3}, {4} గదులు, Rs. {5}, స్థితి {6}."),
    (r"Book (\d+) room\(s\) at (.+) from (\S+) to (\S+) \((\d+) nights\) for Rs\. ([\d,]+) in total\. "
     r"This is a test booking: no real payment is taken\.\n\nPlease confirm to go ahead\.",
     "{1} में {2} से {3} तक ({4} रातें) {0} कमरे बुक करें, कुल Rs. {5}। यह परीक्षण बुकिंग है: कोई असली भुगतान नहीं होगा।\n\nआगे बढ़ने के लिए पुष्टि करें।",
     "{1}లో {2} నుండి {3} వరకు ({4} రాత్రులు) {0} గది బుక్ చేయండి, మొత్తం Rs. {5}. ఇది పరీక్ష బుకింగ్: నిజమైన చెల్లింపు ఉండదు.\n\nకొనసాగడానికి నిర్ధారించండి."),
    (r"Cancel booking (\S+) at (.+) \((\S+) to (\S+)\)\. (.+)\n\nPlease confirm to go ahead\.",
     "{1} की बुकिंग {0} ({2} से {3}) रद्द करें। रिफ़ंड होटल की रद्दीकरण नीति के अनुसार होगा।\n\nआगे बढ़ने के लिए पुष्टि करें।",
     "{1}లో బుకింగ్ {0} ({2} నుండి {3}) రద్దు చేయండి. రీఫండ్ హోటల్ రద్దు విధానం ప్రకారం ఉంటుంది.\n\nకొనసాగడానికి నిర్ధారించండి."),
    (r"Your test booking (\S+) is confirmed: (\S+), (\S+) to (\S+), (\d+) room\(s\), Rs\. ([\d,]+)\.",
     "आपकी परीक्षण बुकिंग {0} पक्की हो गई: {1}, {2} से {3}, {4} कमरे, Rs. {5}।",
     "మీ పరీక్ష బుకింగ్ {0} నిర్ధారించబడింది: {1}, {2} నుండి {3}, {4} గదులు, Rs. {5}."),
    (r"Booking (\S+) is cancelled\. .*", "बुकिंग {0} रद्द कर दी गई है।", "బుకింగ్ {0} రద్దు చేయబడింది."),
]
SEARCH_HEADER = re.compile(r"I found (\d+) hotel\(s\) in (.+):")
SEARCH_LINE = re.compile(r"(\d+\. .+ \(\S+\)): Rs\. ([\d,]+) per night, rating (\S+)")


def translate(message: str, language: str) -> str:
    if language not in ("hi", "te"):
        return message
    column = 1 if language == "hi" else 2
    for row in TEMPLATES:
        match = re.fullmatch(row[0], message)
        if match:
            return row[column].format(*match.groups())
    first, *rest = message.split("\n")
    header = SEARCH_HEADER.fullmatch(first)
    lines = [SEARCH_LINE.fullmatch(line) for line in rest]
    if header and lines and all(lines):
        count, city = header.groups()
        top = f"{city} में {count} होटल मिले:" if language == "hi" else f"{city}లో {count} హోటళ్లు దొరికాయి:"
        each = "{0}: Rs. {1} प्रति रात, रेटिंग {2}" if language == "hi" else "{0}: రాత్రికి Rs. {1}, రేటింగ్ {2}"
        return "\n".join([top] + [each.format(*line.groups()) for line in lines])
    return message


def localize(reply: AgentReply, language: str) -> AgentReply:
    if reply.status in ("answered", "clarify"):  # written by the model, not by our code
        return reply
    return reply.model_copy(update={"message": translate(reply.message, language)})
