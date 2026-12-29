"""Token count for the SAME sentences in English, Hindi and Telugu (Gemini count_tokens).

  python -m src.evaluation.token_cost
  python -m src.evaluation.token_cost --price-per-million 0.10   (take the price from Google's page)
"""
import argparse
import sys

from google import genai

from src.config import get_settings

SENTENCES = {
    "English": ["What is the cancellation policy?", "What time is check-in?", "Show my booking.",
                "Search for hotels in Goa.", "I can't help with that request."],
    "Hindi": ["रद्दीकरण नीति क्या है?", "चेक-इन का समय क्या है?", "मेरी बुकिंग दिखाएँ।",
              "गोवा में होटल खोजें।", "मैं इस अनुरोध में मदद नहीं कर सकता।"],
    "Telugu": ["రద్దు విధానం ఏమిటి?", "చెక్-ఇన్ సమయం ఎంత?", "నా బుకింగ్ చూపించు.",
               "గోవాలో హోటళ్లు వెతుకు.", "ఈ అభ్యర్థనలో నేను సహాయం చేయలేను."],
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-per-million", type=float, default=None, help="input price")
    args = parser.parse_args()
    settings = get_settings()
    if not settings.gemini_api_key:
        sys.exit("Set GEMINI_API_KEY and GEMINI_MODEL in .env first.")
    client = genai.Client(api_key=settings.gemini_api_key)

    totals = {
        language: sum(client.models.count_tokens(model=settings.gemini_model, contents=s).total_tokens
                      for s in sentences)
        for language, sentences in SENTENCES.items()
    }
    print(f"Model: {settings.gemini_model}\n")
    print("| Language | Tokens (5 sentences) | Compared with English |" + (" Cost per 1,000 requests |" if args.price_per_million else ""))
    print("|---|---|---|" + ("---|" if args.price_per_million else ""))
    for language, total in totals.items():
        row = f"| {language} | {total} | {total / totals['English']:.2f}x |"
        if args.price_per_million:
            row += f" {total / 5 * 1000 * args.price_per_million / 1_000_000:.6f} |"
        print(row)


if __name__ == "__main__":
    main()
