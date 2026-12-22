"""One-byte READ of STS3215 Torque_Enable. Never changes torque."""
import json
from joints import FIELD, connect, sample


def request(i):
    if i not in range(1, 7):
        raise ValueError('Invalid ID')
    body = bytes([i, 4, 2, 40, 1])
    return b'\xff\xff' + body + bytes([~sum(body) & 255])


def decode(i, response):
    if (len(response) != 7 or response[:5] != bytes([255, 255, i, 3, 0])
            or sum(response[2:]) % 256 != 255):
        raise ValueError(f'Invalid torque status reply ID {i}')
    return response[5]


def status(port, i):
    if port.in_waiting or port.write(request(i)) != 8:
        raise IOError('Serial channel busy or short request')
    return decode(i, port.read(7))


if __name__ == '__main__':
    with connect() as port:
        row = sample(port)
        row['torque_enable'] = [status(port, i) for i in range(1, 7)]
        row['after'] = sample(port)
    print(row)
    (FIELD/f"torque-{row['start_ms']}.json").write_text(json.dumps(row, indent=2))
