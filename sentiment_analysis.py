import os

import dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

dotenv.load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


class Anaylzer:
    def __init__(self):
        # OpenAI wrapper for Groq API
        self.llm = OpenAI(
            api_key=groq_api_key,
            base_url="https://api.groq.com/openai/v1",
        )

        self.messages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": "Classify the sentiment of the text as positive, negative or neutral",
            },
            {
                "role": "user",
                "content": "I absolutely loved this restaurant!",
            },
            {
                "role": "assistant",
                "content": "sentiment: positive",
            },
            {
                "role": "user",
                "content": "The waiting time was way too long",
            },
            {
                "role": "assistant",
                "content": "sentiment: negative",
            },
            {
                "role": "user",
                "content": "It was an average experience, nothing special",
            },
            {
                "role": "assistant",
                "content": "sentiment: neutral",
            },
        ]

    def sentiment_analysis(self, text):
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            temperature=0.1,
            messages=[*self.messages, {"role": "user", "content": text}],
        )

        return response.choices[0].message.content


def main():
    analyzer = Anaylzer()
    sentiment = analyzer.sentiment_analysis("the movie is perfect")
    print(sentiment)


if __name__ == "__main__":
    main()
