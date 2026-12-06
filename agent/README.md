# Sahulat Assist

This foundation inventories local synthetic support data and checks Gemini model metadata. The check sends no customer identifiers, booking records, or prompts.

## Configure Gemini locally

1. Open [Google AI Studio API keys](https://aistudio.google.com/app/apikey) and copy an existing Gemini API key or create one in an available project. Leave paid billing disabled.
2. From the SahulatAI workspace root, run the following PowerShell commands. The first command creates the file only if it does not already exist.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

3. Paste your key after `GEMINI_API_KEY=`, save, and close the editor. Keep the key in this Git-ignored file. A shell-level `GEMINI_API_KEY` takes precedence over the file.
4. Run the connection check to list models visible to the key that advertise text generation.

```powershell
.\.venv\Scripts\python.exe -m agent.check_gemini
```

To check a particular model, replace `MODEL_ID_FROM_LIST` with a model ID printed by the previous command.

```powershell
.\.venv\Scripts\python.exe -m agent.check_gemini --model MODEL_ID_FROM_LIST
```

Successful model metadata access confirms connectivity and visibility. Model metadata does not establish generation quota. The command exits with 2 when the key is absent and 1 for request or model capability failures.

## Local resource inventory

All data paths below are relative to `data/Sahulat_Data_Pack/clean`. The pack is synthetic.

| File | Rows | Columns or structure |
| --- | ---: | --- |
| `sahulat_policies_faq.md` | — | One Markdown document. H1 title, then six H2 sections with policy bullets. |
| `bookings_lookup.xlsx` | 60 | `Sheet1`; booking_id, customer_id, provider_id, service_id, area, booked_at, scheduled_for, status, quoted_price_pkr, channel, service_name, refund_eligible |
| `customer_requests.xlsx` | 40 | `Sheet1`; Customer Name, Email, Booking ID, Subject, Message, Date |
| `bookings.csv` | 8,073 | booking_id, customer_id, provider_id, service_id, area, booked_at, scheduled_for, status, quoted_price_pkr, channel |
| `services.csv` | 17 | service_id, category, service_name, min_price_pkr, max_price_pkr |
| `payments.csv` | 5,088 | payment_id, booking_id, method, amount_pkr, paid_at, is_flagged_fraud |
| `customers.csv` | 1,200 | customer_id, full_name, gender, email, phone, area, city, signup_date, preferred_language |
| `providers.csv` | 180 | provider_id, provider_name, service_id, category, areas_served, rating_avg, years_experience, verified, joined_date |
| `providers.json` | 180 | JSON array with the provider CSV fields plus service_name, min_price_pkr, max_price_pkr |
| `provider_availability.csv` | 3,166 | provider_id, date, slot |
| `reviews.csv` | 2,274 | review_id, booking_id, rating, comment, reviewed_at |

The help centre sections cover **Refunds**, **Cancellations & rescheduling**, **Pricing**, **Payments**, **Safety**, and **Support hours & escalation**. Section headings provide natural retrieval units. The policy document is the source for support rules. The requests workbook provides example cases, and the lookup workbook supplies booking facts for its 60 records. Join the broader bookings table to the service catalogue via `service_id`, and join payments or reviews via `booking_id` when needed.

The pack also includes a README and messy copies of bookings, customers, and payments with the same columns as their clean equivalents. The inventory found no supplied audio or image assets. No dataset contents leave the workspace during this check.

## Verification

Verified on Python 3.14.10 with google-genai 3.7.0 and python-dotenv 1.2.4. Pip reported no broken requirements. The CLI returned exit code 2 without a key. Seven local checks passed for invalid credentials, denied access, model not found, rate limits, service unavailability, connection failure, and timeout. No authenticated API call was made. All six existing ML inference tests also passed.

## Gemini and Groq routing

The optional environment settings in the root `.env.example` configure Gemini text and image, Groq audio transcription, Groq text fallback, and the output token ceiling. Add `GROQ_API_KEY` to the same ignored `.env` as the Gemini key. Keep your provider projects on their intended billing plans. Provider billing and quota settings are controlled by those accounts.

```powershell
.\.venv\Scripts\python.exe -m agent.check_models
.\.venv\Scripts\python.exe -m agent.check_models --probe --audio PATH_TO_SYNTHETIC_WAV
```

The first command discovers model metadata only. The second makes small synthetic calls. Supply a WAV saying “The sky is blue” to include the audio probe. The diagnostic can save its JSON with `--report`. A nonzero exit indicates at least one probe failed, even when a different Gemini model passed all required capabilities.

`ModelRouter.route()` makes one provider call for a valid request. Use `route("text", prompt)` for Gemini, `route("image", prompt, media=image_bytes, mime_type="image/png")` for vision, or `route("audio", media=audio_bytes, mime_type="audio/wav", filename="clip.wav")` for transcription. Pass `use_text_fallback=True` on text to explicitly choose Groq instead. Provider errors never trigger a cross-provider retry or a billing change. The function-call route returns the proposed name and arguments for later validation and approval.

Prompts are limited to 2,000 characters. The router includes at most six previous turns of 450 characters each and defaults to 128 output tokens. `router.usage` records the provider, operation, model, latency, and provider-reported usage for each attempted SDK operation. Missing usage stays null. Model discovery is counted as an SDK operation and can span multiple provider HTTP requests.

### Live verification

Both local credentials worked for model discovery. Gemini returned 26 models advertising generation and Groq listed 11 active models. Gemini 2.5 Flash-Lite appeared in discovery but its generation request returned model unavailable. Gemini 3.1 Flash-Lite passed all three required probes and is now the default. Groq Whisper Large V3 Turbo transcribed a generated English clip as “The sky is blue.” Groq GPT-OSS 20B passed the optional text probe.

| Successful probe | Total tokens | Client latency |
| --- | ---: | ---: |
| Gemini 3.1 Flash-Lite text | 9 | 1,362.8 ms |
| Gemini 3.1 Flash-Lite image | 1,100 | 1,612.7 ms |
| Gemini 3.1 Flash-Lite function call | 71 | 1,471.7 ms |
| Groq GPT-OSS 20B text | 95 | 984.6 ms |
| Groq Whisper Large V3 Turbo | Unreported | 827.2 ms |

The prior local live diagnostic recorded eight SDK operations: two discoveries, one failed Gemini 2.5 call, and five successful capability probes. The audio duration reported by Groq was 1.804 seconds. Multilingual transcription quality and other discovered models were not tested. No customer data was included in the probes. All six existing ML tests still passed.

## Terminal support workflow

From the workspace root, with the Gemini key already configured:

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -B -m agent.support_demo
```

Enter a synthetic support request in English, Urdu script, Roman Urdu, or mixed Urdu-English. Enter `/draft MESSAGE` to enable drafting for one turn, then `/approve ID` after reviewing a pending draft, `/reject` to discard it, `/logs` to inspect tool and model telemetry, or `/quit` to exit. Tickets persist in `artifacts/support_tickets.sqlite3` by default. A repeated booking and category returns its existing ticket ID. Unlinked drafts deduplicate within their conversation. The model can prepare drafts, and the terminal handles approval locally.

FAQ retrieval indexes the supplied Markdown sections using TF-IDF. Gemini reformulates the customer's query into English, with a local alias map as extra support for common Urdu and Roman Urdu phrases. At most two matching sections go to Gemini. Booking lookup exposes only booking ID, status, scheduled date, service, and quoted price. Refund eligibility comes exclusively from the explicit flag in `bookings_lookup.xlsx`. Rows outside the workbook return Unknown. Common email, mobile and formatted CNIC patterns are redacted before sending text. Use synthetic inputs, since pattern-based redaction cannot detect every identifying detail.

The tool loop allows at most four model rounds and five executed tools per customer turn. Conversation context keeps the latest six text messages. Live conversations use Gemini 3.1 Flash-Lite with the default local configuration. No tool processes refunds or payments.

### Core workflow verification

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v agent.test_support test_demand_inference
.\.venv\Scripts\python.exe -B -m agent.support_demo --verify-live --db artifacts/support_demo.sqlite3 --report artifacts/assist_support_checks.json
```

All six offline support tests and six existing ML tests passed. The live verification used five synthetic turns. English retrieved the pricing policy, Urdu verified B001245 as eligible, Roman Urdu correctly reported B000001 as Unknown, and two mixed-language turns checked booking status and prepared a follow-up draft using the earlier booking ID. A wrong approval ID was rejected. An explicit local demo approval recorded one booking ticket, verified by reading the SQLite row. Duplicate linked requests within the same demo session reuse their ticket ID.

The prior local live report captured five local tool executions and ten Gemini calls, consuming 7,407 input tokens and 313 output tokens (7,720 total), with 18.217 seconds of summed provider-call latency. The language verification covered these examples. Broader phrasing and code-switching quality remain unmeasured.

## Multimodal Streamlit interface

### Restricted synthetic demo

Choose one of the fixed synthetic profiles and click **Start synthetic demo**. Customer A can use fixture booking `B001245`; customer B can use fixture booking `B000001`. The server binds the chosen profile and a unique ticket owner to the browser session. These selectable profiles are synthetic fixtures and **are not production authentication**. Use only the bundled synthetic dataset and synthetic chat, images and recordings. Production requires verified customer authentication and a trusted identity-to-booking mapping.

Click **Enable ticket draft for next typed message** before sending a ticket request. **Confirm Ticket** saves the reviewed draft. Opening a new conversation retains the session identity and recent tickets; opening a new browser session creates an isolated ticket owner. Within the session a linked booking/category pair reuses its existing ticket ID. Legacy SQLite rows without an owner remain on disk and are hidden from the customer interface. Forecast history is also scoped to the current browser session.

Transcription sends audio to Groq and receipt extraction sends images to Google Gemini. The UI displays this before processing. Uploads are capped at 10 MB for audio (60 seconds maximum) and 4 MB for images. The demo allows up to 60 chat submissions, 20 combined transcription and extraction requests, and 20 playback requests per browser session.


Launch the existing application and choose **Sahulat Assist**:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

- Use text chat or open **Voice or receipt** for microphone recording and PNG/JPEG uploads. Choose **Urdu or Urdu-English** for mixed speech when automatic detection is unsuitable. Review and correct the transcript, booking reference, date, and amount before sending. Uploaded receipt fields stay outside the conversation until submitted.
- Use **Spoken playback** to synthesize the latest response on demand. Automatic playback uses a Pakistani Urdu voice for Urdu-script responses and an English voice otherwise. Uzma, Asad, and Sonia are also available explicitly. Playback sends the response to the Edge speech service and plays a completed clip.
- **Confirm Ticket** writes through the existing Python approval gate. **Reject** discards the pending draft. Confirmed tickets appear in the local SQLite history with Pakistan-time timestamps. Use synthetic inputs only. The demo has no authentication and ticket history is shared within the local database.
- **Tool and model activity** shows actual local tool outcomes, provider operation counts, model or voice names, latency, and reported token usage. Chat and media review state persist over Streamlit reruns. **New conversation** clears the session's conversation state and leaves confirmed tickets in SQLite.

### Multimodal verification

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v agent.test_multimodal agent.test_support test_demand_inference
```

All 17 offline tests passed: five multimodal tests, six support tests, and six Demand Intelligence tests. Streamlit AppTest used mocked media capture and checked corrections before submission, one-time processing, confirmation and rejection, one saved ticket across reruns, history, reset, and continued text chat when TTS failed. The local Streamlit app and health endpoints returned HTTP 200.

Separate live tests used synthetic media. Groq correctly transcribed the English sample. Automatic detection returned Devanagari on the Urdu and mixed sample. With the explicit Urdu hint, the Urdu sample returned Urdu script, while the mixed sample retained the digits but missed the booking ID's B prefix. Edge returned MP3 audio from actual agent responses for both Pakistani Urdu voices and the English voice. Gemini OCR passed the English PNG. On the shaped Urdu JPEG, it extracted the correct booking reference, Urdu service, and amount, but changed the date from YYYY-MM-DD to DD-MM-YYYY. The initial unshaped Urdu sample also missed the service. The review controls are essential for exact booking references and dates. Browser microphone permission and speaker playback were not manually tested.
