function bus = udp_testbed_bus(listenPort)
% UDP_TESTBED_BUS Non-blocking UDP control & telemetry bus using built-in
% Java DatagramSocket/DatagramPacket (requires zero extra toolboxes).
%
% Supports:
%   - Receiving non-blocking JSON structs (draining up to 32 queued packets)
%   - Sending compact JSON structs to target host/port (logs warnings on failure)
%   - Clean socket close via bus.close() or onCleanup

    if nargin < 1 || isempty(listenPort)
        listenPort = 0; % Ephemeral send-only/local port
    end

    sock = java.net.DatagramSocket([]);
    sock.setReuseAddress(true);
    sock.bind(java.net.InetSocketAddress(int32(listenPort)));
    sock.setSoTimeout(1); % 1 ms timeout -> practically non-blocking
    sock.setReceiveBufferSize(int32(1048576));
    actualPort = double(sock.getLocalPort());

    bus = struct();
    bus.port   = actualPort;
    bus.socket = sock;
    bus.send   = @(msgStruct, host, port) udp_send_json(sock, msgStruct, host, port);
    bus.poll   = @() udp_poll_json(sock);
    bus.close  = @() safe_close_socket(sock);
end

function ok = udp_send_json(sock, msgStruct, host, port)
    ok = false;
    try
        txt = jsonencode(msgStruct);
        bytes = uint8(txt);
        addr = java.net.InetAddress.getByName(char(string(host)));
        pkt = java.net.DatagramPacket(int8(bytes), numel(bytes), addr, int32(port));
        sock.send(pkt);
        ok = true;
    catch ME
        warning('udp_testbed_bus:SendFailed', ...
            'UDP send to %s:%d failed (%s).', char(string(host)), double(port), ME.message);
    end
end

function msgs = udp_poll_json(sock)
    msgs = {};
    buf = zeros(1, 16384, 'int8');
    maxDrain = 32;
    for k = 1:maxDrain
        try
            pkt = java.net.DatagramPacket(buf, numel(buf));
            sock.receive(pkt);
            len = pkt.getLength();
            if len > 0
                rawBytes = pkt.getData();
                str = char(typecast(rawBytes(1:len), 'uint8')');
                decoded = jsondecode(str);
                msgs{end+1} = decoded; %#ok<AGROW>
            end
        catch ME
            msgTxt = char(string(ME.message));
            if contains(msgTxt, 'SocketTimeoutException') || contains(msgTxt, 'timed out')
                break;
            elseif contains(msgTxt, 'closed')
                warning('udp_testbed_bus:SocketClosed', 'UDP receive polled on closed socket.');
                break;
            else
                warning('udp_testbed_bus:ReceiveError', 'UDP receive/decode error: %s', msgTxt);
                break;
            end
        end
    end
end

function safe_close_socket(sock)
    if isempty(sock), return; end
    try
        if ~sock.isClosed()
            sock.close();
        end
    catch ME
        warning('udp_testbed_bus:CloseFailed', 'UDP socket close failed: %s', ME.message);
    end
end
