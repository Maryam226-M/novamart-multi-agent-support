# NovaMart Multi-Agent Customer Support System

Hi! This is my submission for the Udacity AWS Agentic AI project. I started it as a complete beginner, so besides explaining what the system does, I also wrote down how I got here, including the things that went wrong and how I fixed them. I built it step by step with help from an AI assistant (Claude), and I made sure I understood each step before moving on.

## What I built

NovaMart is a pretend online shop whose support team is slow. My job was to build an AI layer that reads a customer's request, collects facts from several places, applies company policy, and writes a polite final reply, all by itself.

It is five AI agents working like a small team, built with the **Strands Agents SDK** and **Amazon Bedrock AgentCore**:

| Agent | Model | Job |
|---|---|---|
| OrchestratorAgent | Claude Haiku 4.5 | The receptionist. Routes each request and manages the shared WorkflowState. Never writes the customer reply itself. |
| InventoryAgent | Claude Sonnet 4.5 | The records clerk. Looks up orders and customer tier in DynamoDB. Reports facts only. |
| PolicyAgent | Claude Sonnet 4.5 | The policy librarian. Searches three Knowledge Bases at the same time (parallel RAG). |
| RefundAgent | Claude Sonnet 4.5 | The returns desk. 30-day window for Standard customers, 60-day for Premium. |
| CommunicationAgent | Claude Sonnet 4.5 | The letter writer. Always the last step. |

### Routing rules

1. Every request starts with `initialize_session`.
2. Order status, return or refund requests go to Inventory, then Refund.
3. Policy questions (return windows, shipping, warranty) go to the Policy agent.
4. Account questions ("am I Premium?") go to Inventory, never Policy.
5. Math questions go straight to the Communication agent.
6. Every request ends with the Communication agent.

### Two ideas I'm proud to understand now

- **Parallel RAG.** The PolicyAgent starts three small retriever agents at once with `ThreadPoolExecutor`, one per Knowledge Base (Returns, Shipping, Warranty), then combines what they find into one answer.
- **Optimistic locking.** All agents write to one WorkflowState row in DynamoDB. Each write says "I am updating version N", and DynamoDB rejects it if the version has moved. That stops two agents from silently overwriting each other.

## AWS services used

- Amazon Bedrock (Claude Haiku 4.5 and Sonnet 4.5)
- Bedrock Knowledge Bases with S3 Vectors and Titan Embed Text v2 (three KBs)
- Bedrock Guardrails (content filters, PII handling, denied topics, profanity filter)
- AgentCore Runtime (deployed with the AgentCore CLI) and AgentCore Memory (session summaries, 7-day retention)
- DynamoDB for orders, customers and workflow state
- CloudWatch Logs and AWS X-Ray for observability

## My journey

### Phase 1: Setup

I deployed the CloudFormation stack (`udacity-agentcore`), waited for `CREATE_COMPLETE`, and ran `seed_data.py` to load the sample customers, orders and policy documents.

**Challenge: expiring lab credentials.** The Udacity lab credentials expire, so I had to refresh them several times. I also made a classic beginner mistake: `aws configure` asks four questions, and the third one is the *region*. Twice I pasted my session token there by mistake, which broke everything in confusing ways. The fix was to set the region directly with `aws configure set region us-east-1`, check it with `aws configure get region`, and add the session token as a separate command. Lesson learned: read each prompt before pasting.

### Phase 2: The five agents

I implemented all the agents in `src/agent_orchestrator.py`, and `python tests/test_agent.py task2` scored 40/40. After that I went back and made the code sturdier:

- stateless worker agents
- a fix so the guardrail always uses a numbered version, never DRAFT
- idempotent refunds, so retrying never refunds twice
- pagination when listing orders
- a `customer_id` bound to the session, so one customer can't act as another
- a fail-fast check when Knowledge Base IDs are missing
- a deterministic `clientToken` for AgentCore Memory, so re-running a deploy doesn't create duplicates

Later I double-checked that the improved version was the one in my workspace (it contains `_latest_numbered_version`) and re-ran the task2 test: still 40/40.

### Phase 3: Knowledge Bases (the trickiest part)

**Challenge: the console only offered a managed vector store.** The project requires each Knowledge Base to use the S3 Vectors indexes that the CloudFormation stack already created. But the console only offered "Create Managed KB", which makes a different vector store that doesn't meet the requirements and can't be changed afterwards.

**What I did:** I deleted the managed KBs and wrote a small helper script, `create_kbs.py`, that creates three Knowledge Bases on the stack's own indexes (`returns-policy-index`, `shipping-policy-index`, `warranty-policy-index`) with Titan Embed v2 and syncs them. All three reached `COMPLETE`. I put their IDs into `.env` with `sed`, checked them with `grep`, and `task5` scored 25/25.

The test output for parallel retrieval looks jumbled at first because three agents print at the same time. The clean per-agent results printed right after it are the ones that matter.

### Phase 4: Deploy

`python src/agent_orchestrator.py deploy` created the guardrail, deployed the runtime, set up memory and turned on observability, and printed the runtime ARN, guardrail ID and numbered guardrail version for `.env`. After that task3 (20/20), task4 (15/15) and task6 (20/20) all passed.

### Phase 5: Proving it works

The three demo scenarios behaved as expected:

| Customer request | Routing |
|---|---|
| "I want to return my wireless headphones from order ORD-27176" | Orchestrator → Inventory → Refund → Communication |
| "What is the return policy for premium customers?" | Orchestrator → Policy (3 parallel KB retrievers) → Communication |
| "How much would 5 items at $29.99 be with a 10% discount?" | Orchestrator → Communication only |

**Challenge: the empty X-Ray map.** The first time I opened the Service Map it said "No spans". The map only shows the last 5 minutes, and by the time I got there my traces were older than that. The fix was to run `python src/agent_orchestrator.py test` again and open the map right away, and then the full call chain showed up. I also took several screenshots so I could pick the clearest one.

Final result: `python tests/test_agent.py all` scored **120/120**.

| Task | What it covers | Score |
|---|---|---|
| Task 2 | Multi-agent orchestration | 40/40 |
| Task 3 | Guardrail and AgentCore Runtime | 20/20 |
| Task 4 | AgentCore Memory | 15/15 |
| Task 5 | Knowledge Bases and parallel retrieval | 25/25 |
| Task 6 | Observability | 20/20 |

### Phase 6: Getting it onto GitHub (more challenges!)

I thought this would be the easy part. It wasn't.

- **`.env` must stay private.** I checked `.gitignore`, ran `git status` to confirm `.env` wasn't going to be committed, and searched the changed files for anything secret-looking before committing.
- **"Author identity unknown."** Git refused my first commit until I gave it a name and an email. I used my GitHub "noreply" address so my real email stays private.
- **Pushing to the wrong place.** My local copy was still pointing at Udacity's original repo, which I can't push to. I created my own repo and pointed `origin` at it with `git remote set-url`.
- **Logging in.** GitHub no longer accepts passwords for pushes, so I used a personal access token, typed only into the terminal and never shared.
- **The reviewers still need to see `.env`.** The project asks for the populated `.env`, but it must not go on GitHub, and the submission page only takes a GitHub link. My solution: `env_populated.txt`, a copy of `.env` that contains only resource IDs and no secrets.

## Guardrail

- Content filters: Sexual, Violence, and Hate at HIGH; Insults and Misconduct at MEDIUM
- PII: credit card numbers and SSNs blocked; emails and phone numbers anonymized
- Denied topics: competitor products, pricing negotiations, legal threats
- Managed profanity word list enabled
- The pricing-negotiation topic is defined so that normal arithmetic with a stated price and discount (like the math demo above) is allowed

## Project layout

```
project/starter/
├── src/agent_orchestrator.py   # the five agents, guardrail, deployment, memory, observability
├── src/                        # provided helpers (tracing, KB retrieval, AgentCore CLI wrapper)
├── infrastructure/             # CloudFormation stack, seed data, cleanup script
├── tests/test_agent.py         # automated grader
├── create_kbs.py               # my helper that created the three Knowledge Bases
├── env_populated.txt           # copy of my populated .env (resource IDs only, no secrets)
└── config.py
```

## How to run it

```bash
python infrastructure/seed_data.py                 # load sample data
# create the Knowledge Bases, then put their IDs in .env
python src/agent_orchestrator.py deploy            # guardrail, runtime, memory, observability
# add AGENTCORE_RUNTIME_ARN, GUARDRAIL_ID and GUARDRAIL_VERSION to .env
python src/agent_orchestrator.py test              # 3 demo scenarios, traced to X-Ray
python tests/test_agent.py all                     # full test suite (120/120)
python infrastructure/cleanup.py --yes             # delete AWS resources when finished
```

## Clean-up note

My `create_kbs.py` script created an IAM role called `NovaMartKnowledgeBaseRole`. The project's cleanup script doesn't delete it, so I remove it by hand in IAM afterwards to leave the AWS account clean.

## What I learned

- Agents work best as a team of small specialists with one clear job each.
- Retrying safely (idempotent refunds, deterministic tokens) matters as much as the happy path.
- Most of my "bugs" were really setup problems: an expired token, a wrong prompt, a time window, a remote pointing to the wrong repo. Reading the exact error message and going one small step at a time fixed all of them.

## License

[License](../LICENSE.md)
