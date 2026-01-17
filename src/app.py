import streamlit as st
import os
import json
import time
import csv
import io
import uuid
import logging
from logging.handlers import RotatingFileHandler
from abc import ABC, abstractmethod
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables from .env file
load_dotenv()

# ==========================================
# CONFIGURATION & PRICING CONSTANTS
# ==========================================
# Estimated pricing (USD per 1,000 tokens) - Example based on GPT-4o
# Adjust these values based on your specific Azure region/model pricing.
PRICE_PER_1K_INPUT = 0.0050
PRICE_PER_1K_OUTPUT = 0.0150


# ==========================================
# 1. LOGGING SETUP (Custom Batch Format)
# ==========================================
class BatchLogger(logging.LoggerAdapter):
    """
    Custom Logger Adapter to inject [Batch: ID] into every log message.
    matches format: YYYY-MM-DD HH:MM:SS - [Batch: ID] - INFO - Message
    """

    def process(self, msg, kwargs):
        return '[Batch: %s] - %s' % (self.extra['batch_id'], msg), kwargs


def get_logger(batch_id="INIT"):
    # 1. Configure Base Logger
    logger = logging.getLogger("MarketingApp")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        # File Handler
        file_handler = RotatingFileHandler('app.log', maxBytes=5 * 1024 * 1024, backupCount=3)
        formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # Console Handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # 2. Return Adapter with specific Batch ID
    return BatchLogger(logger, {'batch_id': batch_id})


# ==========================================
# 2. PROMPTS & CONFIGURATION
# ==========================================
MARKETING_SYSTEM_PROMPT = """
You are a Senior Marketing Analyst.
Analyze the customer feedback provided.
Output MUST be valid JSON with this exact schema:
{
    "sentiment": "Positive | Neutral | Negative",
    "summary": "1 sentence summary",
    "themes": ["List", "of", "themes"],
    "complaints": ["List of specific complaints"],
    "suggestions": ["Actionable improvement suggestion"]
}
"""


# ==========================================
# 3. HELPER CLASS: DATA HANDLER
# ==========================================
class DataHandler:
    @staticmethod
    def parse_uploaded_file(uploaded_file, logger):
        data = []
        filename = uploaded_file.name
        try:
            logger.info(f"Reading file: {filename} (Size: {uploaded_file.size} bytes)")

            ext = filename.split('.')[-1].lower()
            content = uploaded_file.getvalue().decode("utf-8")

            if ext == 'csv':
                csv_file = io.StringIO(content)
                reader = csv.DictReader(csv_file)
                potential_cols = ['feedback', 'text', 'review', 'body', 'content']
                text_col = next((col for col in potential_cols if col in reader.fieldnames), None)

                if not text_col:
                    logger.error(f"CSV Error: No valid text column found in {filename}")
                    return ["Error: Could not find a 'feedback' or 'text' column in CSV."]

                for row in reader:
                    if row[text_col].strip():
                        data.append(row[text_col])

            elif ext == 'json':
                raw = json.loads(content)
                if isinstance(raw, list):
                    if isinstance(raw[0], dict):
                        data = [item.get('text') or item.get('feedback') for item in raw]
                    else:
                        data = raw
            elif ext == 'txt':
                data = [line.strip() for line in content.split('\n') if line.strip()]

            logger.info(f"Successfully extracted {len(data)} records from file.")
            return data

        except Exception as e:
            logger.error(f"File parsing error: {str(e)}")
            return [f"Error reading file: {str(e)}"]


# ==========================================
# 4. CORE LOGIC: ANALYZERS
# ==========================================
class BaseAnalyzer(ABC):
    @abstractmethod
    def analyze(self, text: str, logger) -> dict:
        pass


class MarketingAIAnalyzer(BaseAnalyzer):
    def __init__(self):
        try:
            self.client = AzureOpenAI(
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
                azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
            )
            self.deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
            # Log initialization globally
            sys_log = get_logger("SYSTEM")
            sys_log.info(f"Azure OpenAI Client initialized for deployment: {self.deployment}")
        except Exception as e:
            sys_log = get_logger("SYSTEM")
            sys_log.error(f"Azure Client Init Failed: {e}")
            self.client = None

    def analyze(self, text: str, logger) -> dict:
        if not self.client:
            return {"error": "Azure Credentials Missing"}

        try:
            start_time = time.time()  # Start Timer

            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": MARKETING_SYSTEM_PROMPT},
                    {"role": "user", "content": text}
                ],
                temperature=0,
                response_format={"type": "json_object"}
            )

            end_time = time.time()  # End Timer
            latency = round(end_time - start_time, 4)

            # 1. Extract Token Usage
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0

            # 2. Calculate Estimated Cost
            cost = (prompt_tokens / 1000 * PRICE_PER_1K_INPUT) + \
                   (completion_tokens / 1000 * PRICE_PER_1K_OUTPUT)

            # 3. Log Usage details
            logger.info(
                f"AI Usage: {total_tokens} tokens (${cost:.5f}) | Prompt: {prompt_tokens}, Completion: {completion_tokens}")

            # 4. Construct Response
            data = json.loads(response.choices[0].message.content)
            data['meta'] = {
                'source': 'Azure AI',
                'latency': latency,
                'tokens': {
                    'prompt': prompt_tokens,
                    'completion': completion_tokens,
                    'total': total_tokens
                },
                'estimated_cost_usd': round(cost, 6)
            }
            return data

        except Exception as e:
            logger.error(f"Azure API Error: {str(e)}")
            return {"error": str(e)}


class BaselineAnalyzer(BaseAnalyzer):
    def __init__(self):
        self.neg_words = {"hate", "slow", "bad", "error", "fail", "expensive", "broken"}
        self.themes_map = {
            "Pricing": ["cost", "price", "money"],
            "Tech": ["bug", "crash", "slow", "error"],
            "Support": ["help", "agent", "service"]
        }

    def analyze(self, text: str, logger) -> dict:
        start_time = time.time()  # Start Timer

        text_lower = text.lower()
        score = sum(1 for w in text_lower.split() if w in {"good", "great", "love"}) - \
                sum(1 for w in text_lower.split() if w in self.neg_words)
        sentiment = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
        themes = [k for k, v in self.themes_map.items() if any(w in text_lower for w in v)]

        end_time = time.time()  # End Timer
        latency = round(end_time - start_time, 4)

        return {
            "sentiment": sentiment,
            "summary": f"Rule-based scan detected {len(themes)} themes.",
            "key_themes": themes,
            "improvement_suggestions": ["Manual review recommended"] if sentiment == "Negative" else [],
            "meta": {
                'source': 'Baseline',
                'latency': latency,
                'tokens': {'total': 0},
                'estimated_cost_usd': 0.0
            }
        }


# ==========================================
# 5. STREAMLIT UI
# ==========================================
def main():
    st.set_page_config(page_title="Marketing Insights AI", layout="wide", page_icon="📊")

    # Initialize Session State
    if 'analysis_results' not in st.session_state:
        st.session_state['analysis_results'] = None
    if 'batch_id' not in st.session_state:
        st.session_state['batch_id'] = None

    # UI Header
    st.title("📊 Marketing Insights Analyzer")
    st.markdown("Compare **Generative AI** vs. **Rule-Based Logic**.")

    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        uploaded_file = st.file_uploader("Upload Feedback File", type=['csv', 'txt', 'json'])
        limit_rows = st.number_input("Max rows to process", min_value=1, max_value=50, value=5)

        start_analysis = st.button("🚀 Run Analysis", type="primary")

    # LOGIC: If Start Button Clicked OR we already have results in memory
    if start_analysis and uploaded_file:
        # 1. Generate new Batch ID
        batch_id = str(uuid.uuid4()).split('-')[0].upper()
        st.session_state['batch_id'] = batch_id

        # 2. Initialize Logger
        logger = get_logger(batch_id)
        logger.info(f"INFO - --- STARTED NEW BATCH: {batch_id} ---")

        # 3. Load Data
        raw_data = DataHandler.parse_uploaded_file(uploaded_file, logger)

        if raw_data and str(raw_data[0]).startswith("Error"):
            st.error(raw_data[0])
        else:
            data_to_process = raw_data[:limit_rows]

            # 4. Run Analysis Loop
            ai_engine = MarketingAIAnalyzer()
            base_engine = BaselineAnalyzer()

            results_buffer = []
            progress_bar = st.progress(0)

            for i, text in enumerate(data_to_process):
                short_text = (text[:60] + '...') if len(text) > 60 else text
                logger.info(f"INFO - Processing Item #{i + 1}: {short_text}")

                base_res = base_engine.analyze(text, logger)
                ai_res = ai_engine.analyze(text, logger)

                results_buffer.append({
                    "id": i + 1,
                    "input": text,
                    "baseline": base_res,
                    "ai": ai_res
                })
                progress_bar.progress((i + 1) / len(data_to_process))

            logger.info(f"INFO - --- BATCH COMPLETE: {batch_id} ---")
            st.session_state['analysis_results'] = results_buffer

    # DISPLAY RESULTS
    if st.session_state['analysis_results']:
        results = st.session_state['analysis_results']

        st.success(f"Analysis Complete (Batch: {st.session_state['batch_id']})")

        for item in results:
            with st.container():
                st.markdown(f"### Feedback #{item['id']}")
                st.info(f"**Customer said:** \"{item['input']}\"")

                col1, col2 = st.columns(2)

                # --- BASELINE COLUMN ---
                with col1:
                    st.markdown("#### 🤖 Baseline")

                    # Sentiment Color Logic
                    sent = item['baseline']['sentiment']
                    if sent == 'Negative':
                        st.error(f"Sentiment: {sent}")
                    elif sent == 'Positive':
                        st.success(f"Sentiment: {sent}")
                    else:
                        st.warning(f"Sentiment: {sent}")

                    st.write(f"**Themes:** {', '.join(item['baseline']['key_themes'])}")
                    st.caption(f"Latency: {item['baseline']['meta']['latency']}s")

                    # Raw JSON Expander
                    with st.expander("View Baseline JSON"):
                        st.json(item['baseline'])

                # --- AI COLUMN ---
                with col2:
                    st.markdown("#### ✨ Azure AI")

                    # Sentiment Color Logic
                    sent = item['ai'].get('sentiment', 'Neutral')
                    if sent == 'Negative':
                        st.error(f"Sentiment: {sent}")
                    elif sent == 'Positive':
                        st.success(f"Sentiment: {sent}")
                    else:
                        st.warning(f"Sentiment: {sent}")

                    st.write(f"**Summary:** {item['ai'].get('summary', '-')}")

                    # Suggestions
                    if item['ai'].get('suggestions'):
                        st.markdown("**Suggestions:**")
                        for s in item['ai']['suggestions']:
                            st.markdown(f"- {s}")

                    # Display Usage & Cost
                    meta = item['ai'].get('meta', {})
                    tokens = meta.get('tokens', {}).get('total', 0)
                    cost = meta.get('estimated_cost_usd', 0.0)
                    latency = meta.get('latency', 0)

                    st.caption(f"⏱ {latency}s | 🪙 {tokens} tokens | 💲 ${cost:.5f}")

                    # Raw JSON Expander
                    with st.expander("View AI JSON"):
                        st.json(item['ai'])

                st.divider()

        # DOWNLOAD BUTTON
        json_str = json.dumps(results, indent=2)
        st.download_button(
            label="📥 Download JSON Results",
            data=json_str,
            file_name=f"analysis_{st.session_state['batch_id']}.json",
            mime="application/json"
        )

    elif not uploaded_file:
        st.info("👈 Please upload a file to start.")


if __name__ == "__main__":
    main()