#!/bin/bash
# Generate TLS certificates for GPU-aware training stack
# Usage: ./generate-certs.sh [output-dir] [days]

set -euo pipefail

OUTPUT_DIR="${1:-./certs}"
DAYS="${2:-365}"
COUNTRY="${COUNTRY:-US}"
STATE="${STATE:-California}"
LOCALITY="${LOCALITY:-San Francisco}"
ORG="${ORG:-GPU-Aware}"
ORG_UNIT="${ORG_UNIT:-Training}"

echo "Generating certificates in ${OUTPUT_DIR} (valid for ${DAYS} days)"

mkdir -p "${OUTPUT_DIR}"
cd "${OUTPUT_DIR}"

# Generate CA private key
echo "Generating CA key..."
openssl genrsa -out ca.key 4096

# Generate CA certificate
echo "Generating CA certificate..."
openssl req -new -x509 -days "${DAYS}" -key ca.key -out ca.crt \
    -subj "/C=${COUNTRY}/ST=${STATE}/L=${LOCALITY}/O=${ORG}/OU=${ORG_UNIT}/CN=GPU-Aware CA"

# Generate server private key
echo "Generating server key..."
openssl genrsa -out server.key 2048

# Create server certificate config
cat > server.cnf << EOF
[req]
distinguished_name = req_distinguished_name
req_extensions = v3_req
prompt = no

[req_distinguished_name]
C = ${COUNTRY}
ST = ${STATE}
L = ${LOCALITY}
O = ${ORG}
OU = ${ORG_UNIT}
CN = coordinator

[v3_req]
basicConstraints = CA:FALSE
keyUsage = nonRepudiation, digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt_names

[alt_names]
DNS.1 = localhost
DNS.2 = coordinator
DNS.3 = coordinator-0
DNS.4 = coordinator-1
DNS.5 = coordinator-2
DNS.6 = coordinator-0.coordinator-headless
DNS.7 = coordinator-1.coordinator-headless
DNS.8 = coordinator-2.coordinator-headless
DNS.9 = *.coordinator-headless.gpu-aware.svc.cluster.local
DNS.10 = coordinator.gpu-aware.svc.cluster.local
IP.1 = 127.0.0.1
EOF

# Generate server CSR
echo "Generating server CSR..."
openssl req -new -key server.key -out server.csr -config server.cnf

# Sign server certificate
echo "Signing server certificate..."
openssl x509 -req -days "${DAYS}" -in server.csr -CA ca.crt -CAkey ca.key \
    -CAcreateserial -out server.crt -extensions v3_req -extfile server.cnf

# Generate client private key (for mTLS)
echo "Generating client key..."
openssl genrsa -out client.key 2048

# Create client certificate config
cat > client.cnf << EOF
[req]
distinguished_name = req_distinguished_name
req_extensions = v3_req
prompt = no

[req_distinguished_name]
C = ${COUNTRY}
ST = ${STATE}
L = ${LOCALITY}
O = ${ORG}
OU = ${ORG_UNIT}
CN = agent

[v3_req]
basicConstraints = CA:FALSE
keyUsage = nonRepudiation, digitalSignature, keyEncipherment
extendedKeyUsage = clientAuth
EOF

# Generate client CSR
echo "Generating client CSR..."
openssl req -new -key client.key -out client.csr -config client.cnf

# Sign client certificate
echo "Signing client certificate..."
openssl x509 -req -days "${DAYS}" -in client.csr -CA ca.crt -CAkey ca.key \
    -CAcreateserial -out client.crt -extensions v3_req -extfile client.cnf

# Cleanup
rm -f *.csr *.cnf *.srl

# Set permissions
chmod 600 *.key
chmod 644 *.crt

echo ""
echo "Certificates generated successfully in ${OUTPUT_DIR}:"
echo "  ca.crt     - CA certificate (distribute to all nodes)"
echo "  ca.key     - CA private key (keep secure!)"
echo "  server.crt - Server certificate (for coordinator)"
echo "  server.key - Server private key (for coordinator)"
echo "  client.crt - Client certificate (for agents)"
echo "  client.key - Client private key (for agents)"
echo ""
echo "Configuration example:"
echo ""
echo "[coordinator.tls]"
echo "enabled = true"
echo "cert_path = \"${OUTPUT_DIR}/server.crt\""
echo "key_path = \"${OUTPUT_DIR}/server.key\""
echo "client_ca_path = \"${OUTPUT_DIR}/ca.crt\"  # For mTLS"
