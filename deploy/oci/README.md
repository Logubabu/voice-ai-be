# Deploying the backend to Oracle Cloud

## 1. VM
- Ubuntu 24.04 on VM.Standard.A1.Flex (Always Free is now 2 OCPU / 12 GB in total).
- VCN ingress rules: TCP 22, 80, 443 and UDP 32768-60999 (WebRTC media).
- Ubuntu images on OCI also have a host firewall:

      sudo iptables -I INPUT -p tcp -m multiport --dports 80,443 -j ACCEPT
      sudo iptables -I INPUT -p udp --dport 32768:60999 -j ACCEPT
      sudo netfilter-persistent save

- Install Docker with the Compose plugin, then:

      sudo usermod -aG docker ubuntu
      sudo mkdir -p /opt/mithra && sudo chown ubuntu:ubuntu /opt/mithra

- Copy `.env.example` to `/opt/mithra/.env` and fill it in.
- Point an A record for API_DOMAIN at the VM's public IP.

## 2. GitHub settings
Repository variables: `OCIR_REGION` (e.g. ap-hyderabad-1), `OCIR_NAMESPACE`,
`OCIR_USERNAME`, `OCIR_REPO` (e.g. mithra-ai-be). Optional: `OCI_USER`, `BUILD_RUNNER`.

Repository secret: `OCIR_AUTH_TOKEN`.

Environments `staging` and `production`, each with secrets `OCI_HOST`, `OCI_SSH_KEY`,
`OCI_KNOWN_HOSTS` (output of `ssh-keyscan <host>`, checked against the VM's fingerprint).
Add a required reviewer on `production`.

## 3. Apply to the repo
Copy these files into the backend repo and delete `.github/workflows/ci-cd.yml`. The old
`deploy/oci/deploy.sh` is replaced. Push to `stage` first.
