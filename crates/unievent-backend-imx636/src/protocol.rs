use std::io;

pub const VENDOR: u16 = 0x1409;
pub const PRODUCT: u16 = 0x8E00;
pub const INTERFACE: u8 = 0;
pub const COMMAND_OUT: u8 = 0x02;
pub const COMMAND_IN: u8 = 0x82;
pub const DATA_IN: u8 = 0x81;
pub const SENSOR_TYPE_REQUEST: u8 = 0x72;
pub const IMX636_TYPE: u8 = 0x31;
pub const IMX646_TYPE: u8 = 0x35;
pub const WIDTH: u16 = 1280;
pub const HEIGHT: u16 = 720;
pub const TRANSFER_BYTES: usize = 128 << 10;

pub const RO_CTRL: u32 = 0x9028;
pub const OUTPUT_DISABLE: u32 = 1 << 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Write(u32, u32),
    Sleep(u32),
}

pub const SERIAL_REQUEST: [u8; 8] = [0x72, 0, 0, 0, 0, 0, 0, 0];

pub const PROBE: [&[u8]; 9] = [
    &[0x79, 0, 0, 0, 0, 0, 0, 0],
    &[0x7a, 0, 0, 0, 0, 0, 0, 0],
    &[0x00, 0, 0x01, 0, 0, 0, 0, 0],
    &[0x03, 0, 0x01, 0, 0x04, 0, 0, 0, 0, 0, 0, 0],
    &SERIAL_REQUEST,
    &[0x00, 0, 0x01, 0, 0, 0, 0, 0],
    &[0x01, 0, 0x01, 0, 0x04, 0, 0, 0, 0, 0, 0, 0],
    &[0x03, 0, 0x01, 0, 0x04, 0, 0, 0, 0, 0, 0, 0],
    &SERIAL_REQUEST,
];

pub const BIASES: [(&str, u32); 13] = [
    ("pr", 0x1000),
    ("fo", 0x1004),
    ("hpf", 0x100C),
    ("diff_on", 0x1010),
    ("diff", 0x1014),
    ("diff_off", 0x1018),
    ("inv", 0x101C),
    ("refr", 0x1020),
    ("reqpuy", 0x1040),
    ("reqpux", 0x1044),
    ("sendreqpdy", 0x1048),
    ("unknown_1", 0x104C),
    ("unknown_2", 0x1050),
];

pub fn bias_word(idac: u8) -> u32 {
    u32::from(idac) | 0x11A1_0000
}

pub fn biased(firmware: u8, offset: i16) -> u8 {
    (i32::from(firmware) + i32::from(offset)).clamp(0, 255) as u8
}

pub fn write_request(address: u32, value: u32) -> [u8; 20] {
    let mut r = [0u8; 20];
    r[..5].copy_from_slice(&[0x02, 0x01, 0x01, 0x40, 0x0c]);
    r[12..16].copy_from_slice(&address.to_le_bytes());
    r[16..20].copy_from_slice(&value.to_le_bytes());
    r
}

pub fn read_request(address: u32) -> [u8; 20] {
    let mut r = [0u8; 20];
    r[..5].copy_from_slice(&[0x02, 0x01, 0x01, 0x00, 0x0c]);
    r[12..16].copy_from_slice(&address.to_le_bytes());
    r[16] = 1;
    r
}

pub fn read_reply(address: u32, reply: &[u8]) -> io::Result<u32> {
    let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("{what} reading register {address:#06x}: {reply:02x?}"));
    if reply.len() != 20 {
        return Err(bad("short reply"));
    }
    if reply[..16] != read_request(address)[..16] {
        return Err(bad("mismatched reply"));
    }
    Ok(u32::from_le_bytes(reply[16..20].try_into().expect("four bytes")))
}

pub const FAILURE_FLAG: u32 = 0x8000_0000;

pub fn write_reply(request: &[u8; 20], reply: &[u8]) -> io::Result<()> {
    let address = u32::from_le_bytes(request[12..16].try_into().expect("four bytes"));
    let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("{what} writing register {address:#06x}: {reply:02x?}"));
    if reply.len() < 16 {
        return Err(bad("short reply"));
    }
    let property = u32::from_le_bytes(reply[..4].try_into().expect("four bytes"));
    let want = u32::from_le_bytes(request[..4].try_into().expect("four bytes"));
    if property == want | FAILURE_FLAG || property == FAILURE_FLAG {
        return Err(bad("the camera refused"));
    }
    if property != want {
        return Err(bad("mismatched property"));
    }
    if u32::from_le_bytes(reply[4..8].try_into().expect("four bytes")) as usize != reply.len() - 8 {
        return Err(bad("size mismatch"));
    }
    if reply[8..16] != request[8..16] {
        return Err(bad("mismatched device or address"));
    }
    Ok(())
}

pub fn serial(reply: &[u8]) -> Option<String> {
    let b = reply.get(8..12)?;
    Some(format!("{:02X}{:02X}{:02X}{:02X}", b[3], b[2], b[1], b[0]))
}

use Step::{Sleep as S, Write as W};

pub fn stop() -> Vec<Step> {
    vec![W(0x0004, 0xF000_5042), W(0x002C, 0x0022_C324), W(RO_CTRL, OUTPUT_DISABLE), S(1000), W(0x9008, 0x644), W(0xB000, 0x2F8), S(300)]
}

pub fn destroy() -> Vec<Step> {
    vec![
        W(0x0070, 0x0040_0008), W(0x006C, 0x0EE4_7114), S(500), W(0xA00C, 0x0002_0400), S(500), W(0xA010, 0x0000_8068), S(200),
        W(0x1104, 0), S(200), W(0xA020, 0x50), S(200), W(0xA004, 0x000B_0500), S(200), W(0xA008, 0x2404), S(200),
        W(0xA000, 0x000B_0500), W(0xB044, 0), W(0xB004, 0xA), W(0xB040, 0xE), W(0xB0C8, 0), W(0xB040, 6), W(0xB040, 4),
        W(0x0000, 0x4F00_6442), W(0x0000, 0x0F00_6442), W(0x00B8, 0x401), W(0x00B8, 0x400), W(0xB07C, 0),
    ]
}

pub fn init(external_trigger: bool) -> Vec<Step> {
    let mut s = vec![
        W(0x001C, 1), W(0x0040_0004, 1), S(1_000_000), W(0x0040_0004, 0), S(500_000), W(0xB000, 0x158), S(1_000_000),
        W(0xB044, 0), S(300), W(0xB004, 0xA), W(0xB040, 0), W(0xB0C8, 0), W(0xB040, 0), W(0xB040, 0),
        W(0x0000, 0x4F00_6442), W(0x0000, 0x0F00_6442), W(0x00B8, 0x400), W(0x00B8, 0x400), W(0xB07C, 0), W(0xB074, 2),
        W(0xB078, 0xA0), W(0x00C0, 0x110), W(0x00C0, 0x210), W(0xB120, 1), W(0xE120, 0), W(0xB068, 4), W(0xB07C, 1), S(10),
        W(0xB07C, 3), S(1000), W(0x00B8, 0x401), W(0x00B8, 0x409), W(0x0000, 0x4F00_6442), W(0x0000, 0x4F00_644A),
        W(0xB080, 0x77), W(0xB084, 0xF), W(0xB088, 0x37), W(0xB08C, 0x37), W(0xB090, 0xDF), W(0xB094, 0x57), W(0xB098, 0x37),
        W(0xB09C, 0x67), W(0xB0A0, 0x37), W(0xB0A4, 0x2F), W(0xB0AC, 0x28), W(0xB0CC, 1), W(0xB000, 0x2F8), W(0xB004, 0x8A),
        W(0xB01C, 0x30), W(0xB020, 0x2000), W(0xB02C, 0xFF), W(0xB030, 0x3E80), W(0xB028, 0xFA0), W(0xA000, 0x000B_0501),
        S(200), W(0xA008, 0x2405), S(200), W(0xA004, 0x000B_0501), S(200), W(0xA020, 0x150), S(200), W(0xB040, 7),
        W(0xB064, 6), W(0xB040, 0xF), S(100), W(0xB004, 0x8A), S(200), W(0xB0C8, 3), S(200), W(0xB044, 1), W(0xB000, 0x2F9),
        W(0x7008, 1), W(0x7000, 0x0007_0001), W(0x8000, 0x0001_E085), W(0x9008, 0x644), W(0x0004, 0xF000_5042),
        W(0x0018, 0x200), W(0x1014, 0x11A1_504D), W(0x9004, 0), S(1000), W(0x9000, 0x200),
        W(0x004C, 0x7641), W(0x004C, 0x7643), W(0x0054, 0x42), S(100), W(0x005C, 0x0020_0082), W(0x005C, 0x0020_0083), S(100),
        W(0x004C, 0x7641), W(0x004C, 0x7643), W(0x0054, 0x1212), W(0x0074, 2), S(10), W(0x0074, 3), S(20), W(0x000C, 1), S(5),
        W(0x000C, 3), W(0x000C, 7), W(0xC008, 0x0008_9C0F), W(0xC000, 5), W(0xD00C, 0x22D), W(0xD004, 0x0100_0B90),
        W(0xD008, 0x0003_0D40), W(0xD0C0, 0x0A11_8004), W(0xD0C4, 0), W(0xD000, 5), W(0x6000, 0x0015_5400), W(0x6004, 0),
        W(0x6028, 2), W(0x602C, 1),
    ];
    s.extend((0..230).map(|i| W(0x6800 + 4 * i, 0x0808_0808)));
    s.push(W(0x602C, 2));
    s.extend((0..256).map(|i| W(0x6400 + 4 * i, ((2 * i + 1) << 16) | (2 * i))));
    s.extend([W(0x6050, 0), W(0x6060, 0), W(0x6070, 0), W(0x6000, 0x0015_5401), W(0x7004, 0xC1FF | (u32::from(external_trigger) << 10))]);
    s
}

pub const MASK_SLOTS: usize = 64;

pub fn mask_word(x: u16, y: u16) -> u32 {
    1 << 31 | u32::from(y) << 16 | u32::from(x)
}

pub fn configure(biases: &[u8; 13], mask: &[(u16, u16)]) -> Vec<Step> {
    let mut s: Vec<Step> = BIASES.iter().zip(biases).map(|(&(_, a), &b)| W(a, bias_word(b))).collect();
    s.extend((0..40).map(|i| W(0x2000 + 4 * i, 0)));
    s.extend((0..23).map(|i| W(0x4000 + 4 * i, if i == 22 { 0x00FF_0000 } else { 0 })));
    s.push(W(0x0004, 0xF000_5062));
    s.extend((0..MASK_SLOTS as u32).map(|i| W(0x9100 + 4 * i, mask.get(i as usize).map_or(0, |&(x, y)| mask_word(x, y)))));
    s
}

pub fn start() -> Vec<Step> {
    vec![W(0xB000, 0x2F9), W(RO_CTRL, 0), W(0x9008, 0x645), W(0x002C, 0x0022_C724), W(0x0004, 0xF000_5442)]
}
