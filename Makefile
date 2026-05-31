.PHONY: run dev deploy logs ssh restart test clean

# Local development
run:
	python main.py

dev:
	watchmedo auto-restart --patterns="*.py" --recursive --ignore-directories -- python main.py

# Run with debug flags
debug:
	python main.py --debug

mock:
	python main.py --debug --mock-signals

# Pi deployment
PI_HOST = paula@192.168.1.27
PI_PATH = /home/paula/nibo
SSH_KEY = ~/.ssh/nibo_pi

deploy:
	rsync -avz --exclude 'venv' --exclude '__pycache__' --exclude '.git' --exclude '.env' \
		-e "ssh -i $(SSH_KEY)" \
		./ $(PI_HOST):$(PI_PATH)/
	ssh -i $(SSH_KEY) $(PI_HOST) "cd $(PI_PATH) && source venv/bin/activate && pip install -r requirements.txt --quiet"
	@echo "Deployed to Pi. Run 'make restart' to restart the service."

deploy-restart: deploy restart

restart:
	ssh -i $(SSH_KEY) $(PI_HOST) "sudo systemctl restart nibo || echo 'Service not installed yet'"

stop:
	ssh -i $(SSH_KEY) $(PI_HOST) "sudo systemctl stop nibo || echo 'Service not running'"

logs:
	ssh -i $(SSH_KEY) $(PI_HOST) "journalctl -u nibo -f"

logs-100:
	ssh -i $(SSH_KEY) $(PI_HOST) "journalctl -u nibo -n 100"

ssh:
	ssh -i $(SSH_KEY) $(PI_HOST)

# Run directly on Pi (for debugging)
pi-run:
	ssh -i $(SSH_KEY) $(PI_HOST) "cd $(PI_PATH) && source venv/bin/activate && python main.py"

pi-debug:
	ssh -i $(SSH_KEY) $(PI_HOST) "cd $(PI_PATH) && source venv/bin/activate && python main.py --debug"

# Setup
setup-pi:
	ssh -i $(SSH_KEY) $(PI_HOST) "cd $(PI_PATH) && python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"

install-service:
	scp -i $(SSH_KEY) scripts/nibo.service $(PI_HOST):/tmp/
	ssh -i $(SSH_KEY) $(PI_HOST) "sudo mv /tmp/nibo.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable nibo"

# Testing
test:
	python -m pytest tests/ -v

test-hardware:
	ssh -i $(SSH_KEY) $(PI_HOST) "cd $(PI_PATH) && source venv/bin/activate && python scripts/test_hardware.py"

# Cleanup
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
