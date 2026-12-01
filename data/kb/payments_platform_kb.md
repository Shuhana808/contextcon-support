# PayFlow Payments Platform — Support Knowledge Base

## 1. API & SDK Overview
- **Base URL:** `https://api.payflow.example/v2`
- **Current SDKs:** `payments-sdk` (v2.12–v2.14), `web-elements` (v3.6–v3.8)
- **Authentication:** Bearer token via `Authorization: Bearer pf_live_...`
- **Standard Support SLA:** Tier-1 response within 15 minutes; Tier-2 engineering escalation within 4 hours.

## 2. 3-D Secure (3DS2 / PSD2 SCA)
- Strong Customer Authentication (SCA) is mandatory for EEA/UK card transactions unless an exemption (`low_value`, `tra`) applies.
- Common error family: `ERR_3DS_TIMEOUT` indicates the issuer ACS challenge did not complete within the configured timeout window. Standard troubleshooting checks network connectivity and issuer status page.

## 3. Webhooks & Security
- PayFlow signs outbound webhook events using HMAC-SHA256.
- Active signature header: `X-PayFlow-Signature-V2`.
- Merchants can rotate signing secrets in **Dashboard > Developers > Webhooks**. During rotation, both primary and secondary secrets remain active for 24 hours.
- Common error: `HTTP 401 ERR_SIG_MISMATCH` occurs when the computed HMAC digest does not match the header value.

## 4. Digital Wallets (Apple Pay & Google Pay)
- Apple Pay requires domain verification via `/.well-known/apple-developer-merchantid-domain-association` served over HTTPS.
- `web-elements` automatically mounts eligible wallet buttons based on browser capabilities.

## 5. Payouts & Settlements (SEPA / SWIFT)
- Standard SEPA transfers settle within 1 business day; SEPA Instant settles in under 30 seconds for supported banks.
- Payouts flagged for compliance review transition to `PENDING_REVIEW` until cleared by Risk Ops.

## 6. Idempotency & Retries
- All `POST /v2/charges` and `POST /v2/subscriptions/renew` requests support the `Idempotency-Key` header (UUIDv4 recommended, retained for 24 hours).
- Reusing a key with different request parameters returns `HTTP 409 IDEMPOTENCY_PAYLOAD_MISMATCH`.

## 7. Billing, Tax & Account Policies
- Monthly VAT invoices are generated on the 1st of each month under **Dashboard > Billing > Invoices**.
- PCI-DSS Attestation of Compliance (AoC) documents are available upon request for active live accounts.
- API rate limits default to 100 requests/second in live mode; enterprise bursts require manual limit increases by Account Management.