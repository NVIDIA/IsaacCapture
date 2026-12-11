// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <arpa/inet.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/pem.h>
#include <openssl/rand.h>
#include <openssl/rsa.h>
#include <openssl/x509v3.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
namespace
{
void require(bool ok, const char* operation)
{
    if (!ok)
        throw std::runtime_error(operation);
}
std::string base64(const unsigned char* bytes, std::size_t size)
{
    std::string result(4 * ((size + 2) / 3), '\0');
    result.resize(EVP_EncodeBlock(reinterpret_cast<unsigned char*>(result.data()), bytes, static_cast<int>(size)));
    std::replace(result.begin(), result.end(), '+', '-');
    std::replace(result.begin(), result.end(), '/', '_');
    while (!result.empty() && result.back() == '=')
        result.pop_back();
    return result;
}
std::string base64(const std::string& value)
{
    return base64(reinterpret_cast<const unsigned char*>(value.data()), value.size());
}
std::string random_string(std::size_t count)
{
    std::vector<unsigned char> bytes(count);
    require(RAND_bytes(bytes.data(), static_cast<int>(bytes.size())) == 1, "Secure random generation failed");
    return base64(bytes.data(), bytes.size());
}
void write_private(const fs::path& path, const std::string& value)
{
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0)
        throw std::runtime_error("Cannot create " + path.string() + ": " + std::strerror(errno));
    std::size_t offset = 0;
    while (offset < value.size())
    {
        const auto written = ::write(fd, value.data() + offset, value.size() - offset);
        if (written < 0 && errno == EINTR)
            continue;
        if (written <= 0)
        {
            ::close(fd);
            throw std::runtime_error("Cannot write " + path.string());
        }
        offset += static_cast<std::size_t>(written);
    }
    require(::close(fd) == 0, "Cannot close generated file");
}
void directory(const fs::path& path)
{
    if (::mkdir(path.c_str(), 0700) != 0)
        throw std::runtime_error("Cannot create directory " + path.string());
}
using Key = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;
using Cert = std::unique_ptr<X509, decltype(&X509_free)>;
Key key()
{
    std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)> context(
        EVP_PKEY_CTX_new_id(EVP_PKEY_RSA, nullptr), EVP_PKEY_CTX_free);
    require(
        context && EVP_PKEY_keygen_init(context.get()) > 0 && EVP_PKEY_CTX_set_rsa_keygen_bits(context.get(), 2048) > 0,
        "RSA initialization failed");
    EVP_PKEY* result = nullptr;
    require(EVP_PKEY_keygen(context.get(), &result) > 0, "RSA generation failed");
    return Key(result, EVP_PKEY_free);
}
void extension(X509* cert, X509* issuer, int nid, const std::string& value)
{
    X509V3_CTX context{};
    X509V3_set_ctx(&context, issuer, cert, nullptr, nullptr, 0);
    std::unique_ptr<X509_EXTENSION, decltype(&X509_EXTENSION_free)> ext(
        X509V3_EXT_conf_nid(nullptr, &context, nid, value.c_str()), X509_EXTENSION_free);
    require(ext && X509_add_ext(cert, ext.get(), -1) == 1, "Certificate extension failed");
}
Cert certificate(EVP_PKEY* public_key, const std::string& name, EVP_PKEY* issuer_key, X509* issuer, const std::string& address)
{
    Cert cert(X509_new(), X509_free);
    require(bool(cert), "Certificate allocation failed");
    require(X509_set_version(cert.get(), 2) == 1, "Certificate version failed");
    unsigned char serial[16];
    require(RAND_bytes(serial, sizeof serial) == 1, "Certificate serial failed");
    serial[0] &= 0x7f;
    std::unique_ptr<BIGNUM, decltype(&BN_free)> number(BN_bin2bn(serial, sizeof serial, nullptr), BN_free);
    require(number && BN_to_ASN1_INTEGER(number.get(), X509_get_serialNumber(cert.get())),
            "Certificate serial conversion failed");
    require(X509_gmtime_adj(X509_getm_notBefore(cert.get()), -3600) &&
                X509_gmtime_adj(X509_getm_notAfter(cert.get()), 7 * 86400),
            "Certificate validity failed");
    require(X509_set_pubkey(cert.get(), public_key) == 1, "Certificate public key failed");
    auto* subject = X509_get_subject_name(cert.get());
    require(X509_NAME_add_entry_by_txt(
                subject, "CN", MBSTRING_ASC, reinterpret_cast<const unsigned char*>(name.c_str()), -1, -1, 0) == 1,
            "Certificate subject failed");
    require(X509_set_issuer_name(cert.get(), issuer ? X509_get_subject_name(issuer) : subject) == 1,
            "Certificate issuer failed");
    extension(cert.get(), issuer ? issuer : cert.get(), NID_basic_constraints,
              issuer ? "critical,CA:FALSE" : "critical,CA:TRUE");
    extension(cert.get(), issuer ? issuer : cert.get(), NID_key_usage,
              issuer ? "critical,digitalSignature,keyEncipherment" : "critical,keyCertSign,cRLSign");
    if (issuer)
    {
        extension(cert.get(), issuer, NID_ext_key_usage, "serverAuth");
        extension(cert.get(), issuer, NID_subject_alt_name, "IP:" + address);
    }
    require(X509_sign(cert.get(), issuer_key, EVP_sha256()) > 0, "Certificate signing failed");
    return cert;
}
template <class Writer>
std::string pem(Writer writer)
{
    std::unique_ptr<BIO, decltype(&BIO_free)> bio(BIO_new(BIO_s_mem()), BIO_free);
    require(bio && writer(bio.get()) == 1, "PEM serialization failed");
    char* data = nullptr;
    const auto size = BIO_get_mem_data(bio.get(), &data);
    require(size > 0, "Empty PEM output");
    return { data, static_cast<std::size_t>(size) };
}
std::string token(const std::string& key_id,
                  const std::string& secret,
                  const std::string& room,
                  const std::string& identity,
                  int hours,
                  bool publish,
                  bool subscribe,
                  bool data)
{
    auto boolean = [](bool v) { return v ? "true" : "false"; };
    const auto now = std::time(nullptr);
    const std::string claims =
        "{\"iss\":\"" + key_id + "\",\"sub\":\"" + identity + "\",\"nbf\":" + std::to_string(now - 60) +
        ",\"exp\":" + std::to_string(now + hours * 3600) + ",\"video\":{\"roomJoin\":true,\"room\":\"" + room +
        "\",\"canPublish\":" + boolean(publish) + ",\"canSubscribe\":" + boolean(subscribe) +
        ",\"canPublishData\":" + boolean(data) + "}}";
    const auto signed_data = base64("{\"alg\":\"HS256\",\"typ\":\"JWT\"}") + "." + base64(claims);
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int size = 0;
    require(HMAC(EVP_sha256(), secret.data(), static_cast<int>(secret.size()),
                 reinterpret_cast<const unsigned char*>(signed_data.data()), signed_data.size(), digest, &size),
            "Token signing failed");
    return signed_data + "." + base64(digest, size);
}
void populate(const fs::path& root, const std::string& address, int hours)
{
    const auto id = "mb-" + random_string(8), secret = random_string(48);
    auto room = "media-bridge-" + random_string(6);
    std::transform(
        room.begin(), room.end(), room.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    write_private(root / ".gitignore", "*\n");
    for (const std::string role : { "host", "client" })
    {
        directory(root / role);
        write_private(
            root / role / "video.token", token(id, secret, room, role == "client" ? "client-camera" : "host-video",
                                               hours, role == "client", role == "host", false));
        write_private(
            root / role / "messages.token", token(id, secret, room, role + "-session", hours, false, false, true));
        write_private(root / role / "connection.env",
                      "export LIVEKIT_URL=wss://" + address + ":8443\nexport LIVEKIT_ROOM=" + room + "\n");
    }
    write_private(root / "host/livekit.yaml",
                  "development: false\nport: 7880\nbind_addresses: [127.0.0.1]\nkeys:\n  " + id + ": " + secret +
                      "\nrtc:\n  node_ip: " + address +
                      "\n  use_external_ip: false\n  tcp_port: 7881\n  udp_port: 7882\n  ips:\n    includes: [" +
                      address + "/32]\n  data_channel_max_buffered_amount: 1048576\nlogging:\n  level: info\n");
    directory(root / "host/tls");
    auto ca_key = key();
    auto server_key = key();
    auto ca = certificate(ca_key.get(), "Media Bridge Test CA", ca_key.get(), nullptr, "");
    auto server = certificate(server_key.get(), address, ca_key.get(), ca.get(), address);
    const auto ca_pem = pem([&](BIO* b) { return PEM_write_bio_X509(b, ca.get()); });
    for (const std::string role : { "host", "client" })
        write_private(root / role / "ca.crt", ca_pem);
    write_private(root / "host/tls/server.crt", pem([&](BIO* b) { return PEM_write_bio_X509(b, server.get()); }));
    write_private(root / "host/tls/server.key",
                  pem([&](BIO* b)
                      { return PEM_write_bio_PrivateKey(b, server_key.get(), nullptr, nullptr, 0, nullptr, nullptr); }));
    // The signing key exists only during generation; clients receive no server or CA private key.
    write_private(
        root / "host/nginx.conf",
        "events {}\nhttp {\n access_log off;\n map $http_upgrade $connection_upgrade { default upgrade; '' close; }\n server {\n listen " +
            address + R"(:8443 ssl;
 ssl_certificate /etc/nginx/tls/server.crt;
 ssl_certificate_key /etc/nginx/tls/server.key;
 ssl_protocols TLSv1.2 TLSv1.3;
 location / {
 proxy_pass http://127.0.0.1:7880;
 proxy_http_version 1.1;
 proxy_set_header Upgrade $http_upgrade;
 proxy_set_header Connection $connection_upgrade;
 proxy_set_header Host $host;
 proxy_read_timeout 3600s;
 proxy_buffering off;
 }
 }
}
)");
    write_private(root / "host/compose.yaml", "name: " + room + R"(
services:
  livekit:
    image: livekit/livekit-server:v1.13.7
    network_mode: host
    command: [--config, /etc/livekit.yaml]
    volumes: ["./livekit.yaml:/etc/livekit.yaml:ro"]
  signaling:
    image: nginx:1.28.0-alpine
    network_mode: host
    depends_on: [livekit]
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./tls/server.crt:/etc/nginx/tls/server.crt:ro
      - ./tls/server.key:/etc/nginx/tls/server.key:ro
)");
}
std::map<fs::path, bool> contents(const fs::path& root)
{
    require(fs::is_directory(fs::symlink_status(root)), "Bundle must be a real directory, not a symlink");
    std::map<fs::path, bool> result;
    for (const auto& entry : fs::recursive_directory_iterator(root))
    {
        const auto status = entry.symlink_status();
        require(fs::is_directory(status) || fs::is_regular_file(status), "Unexpected file or symlink in bundle");
        result.emplace(entry.path().lexically_relative(root), fs::is_directory(status));
    }
    return result;
}
void generate(const fs::path& output, const std::string& address, int hours, bool replace)
{
    // Stage beside the output: rename stays on one filesystem; failures preserve existing credentials.
    auto temp = output.parent_path() / ("." + output.filename().string() + ".new-" + random_string(9));
    directory(temp);
    const auto ready = temp / "bundle";
    const auto old = output.parent_path() / ("." + output.filename().string() + ".previous-" + random_string(9));
    bool moved_old = false;
    try
    {
        directory(ready);
        populate(ready, address, hours);
        if (fs::exists(fs::symlink_status(output)))
        {
            require(replace, "Output already exists; stop the previous server and use --replace");
            auto actual = contents(output), expected = contents(ready);
            // Accept the exact legacy generator layout when migrating, but never arbitrary extra files.
            for (const auto& name : { "ca.crt", "ca.key", "ca.srl", "server.csr", "server.ext" })
            {
                auto entry = actual.find(fs::path("host/tls") / name);
                require(entry == actual.end() || !entry->second, "Legacy TLS artifacts must be regular files");
                if (entry != actual.end())
                    actual.erase(entry);
            }
            require(actual == expected, "Refusing to replace unexpected bundle contents");
            require(!fs::exists(fs::symlink_status(old)), "Rollback location already exists");
            fs::rename(output, old);
            moved_old = true;
        }
        fs::rename(ready, output);
    }
    catch (...)
    {
        if (moved_old)
        {
            std::error_code error;
            fs::rename(old, output, error);
            if (error)
                std::cerr << "Previous credentials preserved at " << old << '\n';
        }
        std::error_code ignored;
        fs::remove_all(temp, ignored);
        throw;
    }
    std::error_code cleanup_error;
    fs::remove_all(temp, cleanup_error);
    if (cleanup_error)
        std::cerr << "Bundle is ready; cannot remove staging directory: " << cleanup_error.message() << '\n';
    if (moved_old)
    {
        fs::remove_all(old, cleanup_error);
        if (cleanup_error)
            std::cerr << "Bundle is ready; remove previous credentials at " << old << ": " << cleanup_error.message()
                      << '\n';
    }
}
}
int main(int argc, char** argv)
{
    try
    {
        std::string address, destination;
        int hours = 24;
        bool replace = false;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--help")
            {
                std::cout << "media_bridge_setup_network --host-ip IPv4 --output DIR [--hours 24] [--replace]\n";
                return 0;
            }
            if (arg == "--replace")
            {
                replace = true;
                continue;
            }
            require(i + 1 < argc, "Missing option value");
            const std::string value = argv[++i];
            if (arg == "--host-ip")
                address = value;
            else if (arg == "--output")
                destination = value;
            else if (arg == "--hours")
            {
                std::size_t used;
                hours = std::stoi(value, &used);
                require(used == value.size(), "Invalid hours");
            }
            else
                throw std::invalid_argument("Unknown option: " + arg);
        }
        in_addr parsed{};
        require(inet_pton(AF_INET, address.c_str(), &parsed) == 1, "Use the host LAN/VPN IPv4 address");
        const auto ip = ntohl(parsed.s_addr);
        require((ip >> 24) != 0 && (ip >> 24) != 127 && (ip >> 24) < 224 && (ip >> 16) != 0xa9fe,
                "Use a unicast LAN/VPN IPv4 address");
        require(hours >= 1 && hours <= 168, "Token lifetime must be between 1 and 168 hours");
        require(!destination.empty(), "--output is required");
        const auto output = fs::absolute(destination).lexically_normal();
        require(output.has_filename() && output != output.root_path(), "Invalid output directory");
        fs::create_directories(output.parent_path());
        generate(output, address, hours, replace);
        std::cout << "Created " << output << "/host and /client for the same room.\nTokens expire in " << hours
                  << " hours; certificates expire in 7 days.\nKeep host private; transfer only client.\n"
                     "This generation did not install packages or start services.\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "Network setup: " << error.what() << '\n';
        return 1;
    }
}
