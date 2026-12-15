#include "server_lan.h"
#include <iostream>

int main() {
  using qwen35x::server::lan_address;
  for (auto ip : {"127.0.0.1", "127.0.0.2", "::1", "10.1.2.3", "172.16.0.1",
                  "172.31.255.254", "192.168.1.2", "fc00::1", "fdff::2",
                  "::ffff:192.168.1.2", "::ffff:ac10:1"}) {
    if (!lan_address(ip)) {
      std::cerr << "Unexpected LAN denial for " << ip << '\n';
      return 1;
    }
  }
  for (auto ip : {"", "localhost", "192.168.1.2.example", "0.0.0.0", "::", "172.15.255.255",
                  "172.32.0.0", "192.169.0.1", "203.0.113.1", "2001:db8::1", "fe80::1",
                  "::ffff:203.0.113.1", "::192.168.1.2"}) {
    if (lan_address(ip)) {
      std::cerr << "Unexpected LAN access for " << ip << '\n';
      return 1;
    }
  }
}
