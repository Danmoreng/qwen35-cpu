#pragma once

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#endif
#include <string>

namespace qwen35x::server {

// Accept only loopback, RFC 1918 IPv4 and RFC 4193 unique local IPv6.
inline bool lan_address(const std::string &address) {
  auto private_v4 = [](const unsigned char *ip) {
    return ip[0] == 127 || ip[0] == 10 ||
           (ip[0] == 172 && ip[1] >= 16 && ip[1] <= 31) ||
           (ip[0] == 192 && ip[1] == 168);
  };
  in_addr v4{};
  if (inet_pton(AF_INET, address.c_str(), &v4) == 1)
    return private_v4(reinterpret_cast<const unsigned char *>(&v4));
  in6_addr v6{};
  if (inet_pton(AF_INET6, address.c_str(), &v6) != 1) return false;
  if (IN6_IS_ADDR_V4MAPPED(&v6)) return private_v4(v6.s6_addr + 12);
  return IN6_IS_ADDR_LOOPBACK(&v6) || (v6.s6_addr[0] & 0xfe) == 0xfc;
}

} // namespace qwen35x::server
