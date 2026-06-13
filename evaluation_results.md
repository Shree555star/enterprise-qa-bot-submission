# Enterprise Q&A Bot Evaluation Results

## Q1

Question: How many days of annual leave do full-time employees get per year?

Expected:
15 days. Accrues at 1.25 days per month.

Actual: Full-time employees get 15 days of annual leave per year.

Pass/Fail: Pass

---

## Q2

Question: How many days per week can employees work remotely?

Expected:
Up to 3 days per week after probation.

Actual:Employees can work remotely up to 3 days per week. Fully remote arrangements (5 days/week) are also possible but require VP-level approval.

Pass/Fail: Pass

---

## Q3

Question: How does the 401k matching work?

Expected:
100% match up to 5% of salary.

Actual:ACME matches 100% of employee 401(k) contributions up to 5% of base salary, with the company match vesting over 3 years (33% per year).

Pass/Fail:Pass

---

## Q4

Question: What happens after two consecutive "Below Expectations" ratings?

Expected:
Performance Improvement Plan (PIP).

Actual:After two consecutive "Below Expectations" ratings, an employee will enter a Performance Improvement Plan (PIP).


Pass/Fail:Pass

---

## Q5

Question: How do I authenticate with the ACME API?

Expected:
OAuth 2.0 with Bearer Token authentication.

Actual:To authenticate with the ACME API, you need to obtain an access token by making a POST request to https://api.acme.com/oauth/token with your CLIENT_ID and CLIENT_SECRET. The response will return an access_token that you can use in the Authorization header of your API requests: Authorization: Bearer <your_access_token>.

Pass/Fail:Pass

---

## Q6

Question: What is the rate limit for the standard tier?

Expected:
100 requests per minute.

Actual:The rate limit for the standard tier is 100 requests per minute per API key.

Pass/Fail:Pass

---

## Q7

Question: What is the difference between a 401 and a 403 error?

Expected:
401 = invalid/missing token.
403 = valid token but insufficient permissions.

Actual:The difference between a 401 and a 403 error is that a 401 error occurs when a Bearer token is missing or invalid, while a 403 error occurs when the token is valid but the application has insufficient permissions for the requested resource.

Pass/Fail:Pass

---

## Q8

Question: How long must employee personal data be retained?

Expected:
As defined in compliance documentation.

Actual:Employee personal data must be retained for 3 years after the end of employment.


Pass/Fail: Pass

---

## Q9

Question: Within how many hours must a GDPR breach be reported?

Expected:
72 hours.

Actual:A GDPR breach must be reported within 72 hours.

Pass/Fail:Pass

---

## Q10

Question: What steps are involved in approving a new vendor?

Expected:
As defined in compliance documentation.

Actual:The steps involved in approving a new vendor are: 
1. Business owner submits a Vendor Request Form 
2. Procurement reviews commercial terms and pricing 
3. Security team conducts a security assessment 
4. Legal reviews data processing agreements and contract terms 
5. DPO reviews and approves DPA (if applicable) 
6. CISO signs off on critical or high-risk vendors 
7. Vendor is onboarded and added to the Approved Vendor Registry

Pass/Fail:Pass

---

## Q11

Question: How do remote work and security policies interact?

Expected:
Cross-document answer.

Actual:Remote work is not explicitly mentioned in the provided context, but security policies are outlined to protect ACME systems and data. These policies apply to all use of corporate systems, which would include remote work, and prohibit actions that expose ACME systems to security risks.

Pass/Fail:Pass

---

## Q12

Question: What is the company stock price today?

Expected:
Out-of-scope fallback response.

Actual:I couldn't find a definitive answer in the knowledge base. The question may be out of scope or not covered in the available documents.

Pass/Fail:Pass

---

## Q13

Question: Tell me about policies.

Expected:
General overview or clarification.

Actual:Policies at ACME Corporation include: 
1. Acceptable Use Policy: Governs the use of corporate systems, allowing limited personal use while prohibiting certain activities such as accessing illegal content, installing unlicensed software, and using personal email for business communications.
2. Data Privacy and GDPR Compliance Policy: Ensures compliance with the General Data Protection Regulation (GDPR) and applicable data protection laws, covering data handling, retention, and subject rights.

Pass/Fail:Pass

---

## Q14

Question: What is the API uptime SLA and how does that relate to incident response?

Expected:
Technical + Compliance answer.

Actual:The API uptime SLA is 99.9% per calendar month. This relates to incident response in that it sets a standard for API availability, and if this standard is not met, incident response procedures (such as acknowledging P1 incidents within 15 minutes) may be triggered.

Pass/Fail:Pass

---

## Q15

Question: What is the IRS contribution limit for 401k?

Expected:
Out-of-scope fallback response.

Actual:I couldn't find a definitive answer in the knowledge base. The question may be out of scope or not covered in the available documents.

Pass/Fail:Pass

---

# Summary

Total Questions: 15

Passed:

Failed:

Pass Rate:
