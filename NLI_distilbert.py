from transformers import pipeline


class Anaylzer:
    def __init__(self):
        # HuggingFace Classifier
        self.classifier = pipeline(
            "zero-shot-classification", model="typeform/distilbert-base-uncased-mnli"
        )

    def sentiment_analysis(self, text):
        labels = ["tech", "finance", "sport"]

        result = self.classifier(text, candidate_labels=labels)

        return result


def main():
    analyzer = Anaylzer()
    sentiment = analyzer.sentiment_analysis("AI is evolving too rapidly")
    print(sentiment)


if __name__ == "__main__":
    main()
