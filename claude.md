# Portfolio Agent — Infrastructure

## EC2 Instance
- **Instance ID**: i-0ffe8a3b3ea735f7c
- **Region**: eu-central-1
- **Type**: t3.small
- **Key**: dlp_fra (~/.pem at ~/dlp_fra.pem)
- **Security Group**: portfolio-agent-sg (sg-017e4215ebea3ddb0)
- **IAM Role**: EC2DevInstanceBedrockRole
- **AMI**: ami-005f97cc4a61dd3b4 (Ubuntu)
- **User**: ubuntu
- **App path**: /home/ubuntu/portfolio-agent
- **Venv**: /home/ubuntu/portfolio-agent/venv

## SSH
```bash
ssh -i ~/dlp_fra.pem ubuntu@<PUBLIC_IP>
```
Note: public IP changes on stop/start. Check with:
```bash
aws ec2 describe-instances --region eu-central-1 --instance-ids i-0ffe8a3b3ea735f7c --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
```

## Deploy
After any code change, deploy AND restart:
```bash
IP=$(aws ec2 describe-instances --region eu-central-1 --instance-ids i-0ffe8a3b3ea735f7c --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
rsync -avz --exclude='data/' --exclude='logs/' --exclude='__pycache__' --exclude='.env' --exclude='.git' -e "ssh -i ~/dlp_fra.pem" /Users/dmlaptev/projects/port-man/ ubuntu@$IP:/home/ubuntu/portfolio-agent/
ssh -i ~/dlp_fra.pem ubuntu@$IP "sudo systemctl restart portfolio-agent"
```
To deploy .env separately:
```bash
scp -i ~/dlp_fra.pem /Users/dmlaptev/projects/port-man/.env ubuntu@$IP:/home/ubuntu/portfolio-agent/.env
```

## Service
```bash
sudo cp /home/ubuntu/portfolio-agent/portfolio-agent.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable portfolio-agent
sudo systemctl start portfolio-agent
journalctl -u portfolio-agent -f
```

## Post-deploy checklist
1. Kill any stale `python main.py --bot-only` processes: `ps aux | grep 'python main' | grep -v grep` — only the systemd-managed process should be running. Multiple bot instances cause Telegram `Conflict: terminated by other getUpdates request` errors.
2. The service runs the 6h task on startup. Wait for `=== 6-HOUR TASK END ===` in logs before testing bot commands.
3. Verify with: `journalctl -u portfolio-agent --no-pager -n 20`

## Test bot only
```bash
cd /home/ubuntu/portfolio-agent && source venv/bin/activate && python main.py --bot-only
```

## CLI
```bash
python main.py --run 6h      # FRED, prices, thresholds, EDGAR filings
python main.py --run 24h     # ECB, policy feeds, central bank minutes
python main.py --run health   # health check
python main.py --run all      # 6h + 24h
python main.py --init-db      # initialize DB only
python main.py --bot-only     # Telegram bot without scheduler
```

## Telegram bot commands
- `/check` — run threshold checks on demand, send recommendations (bypasses 24h cooldown)
- `/status` — show current portfolio summary from DB
- Free text — parsed as portfolio update (merged with existing holdings via Claude)
- Photo(s) — screenshot analysis, extracts holdings and updates DB

## Architecture notes

### Recommendations (output/recommendations.py)
Replaced the old alerts + digest system. Each signal fires independently:
- `on_threshold_breach()` — macro indicator crosses threshold
- `on_filing_signal()` — significant EDGAR filing (8-K, 10-Q, 10-K, or unusual Form 4)
- `on_policy_signal()` — high-relevance policy event

Pipeline: gate check → portfolio context from DB → **macro snapshot of ALL indicators** → Claude call → Telegram plain text → DB log.

The macro snapshot is critical: a single breached indicator triggers the review, but Claude sees the full picture (all indicators, their values, directions, statuses) to calibrate the recommendation. Without it, Claude panics about one signal in isolation.

24h cooldown dedup per signal key (bypassed for on-demand `/check`).

### FRED indicator codes — gotchas
- `MICH` = UMich 1-Year Inflation Expectations (percent, ~2-5% normal). NOT consumer sentiment.
- `UMCSENT` = UMich Consumer Sentiment Index (index, ~50-100 normal). This is the one for recession signals.
- Always verify FRED series codes at https://fred.stlouisfed.org/series/CODE before adding.

### No hardcoded personal info
Portfolio data comes only from DB (populated via screenshots or text messages from user).
Do NOT hardcode employer info, salary, specific allocations, or personal details in source code.
All portfolio context is built dynamically from `portfolio_holdings` table at recommendation time.
