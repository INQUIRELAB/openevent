use sha2::{Digest as _, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Digest {
    Sha256(&'static str),
    Md5(&'static str),
}

#[derive(Clone, Copy, Debug)]
pub enum Source {
    Url(&'static str),
    Manual(&'static str),
}

#[derive(Clone, Copy, Debug)]
pub struct Remote {
    pub dataset: &'static str,
    pub split: &'static str,
    pub file_name: &'static str,
    pub source: Source,
    pub digest: Option<Digest>,
    pub digest_source: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetched {
    pub path: PathBuf,
    pub sha256: String,
    pub downloaded: bool,
}

const TONIC_NMNIST: &str = "tonic/datasets/nmnist.py (github.com/neuromorphs/tonic)";
const MENDELEY_NCALTECH: &str = "Mendeley Data API sha256 for dataset cy6cvx3ryv (data.mendeley.com/public-api/datasets/cy6cvx3ryv/files), read 2026-10-29";
const FIGSHARE_GESTURE: &str = "figshare file API md5 for article 21428184, supplied equals computed, read 2026-10-29; the same value is in tonic/datasets/dvsgesture.py";
const FIGSHARE_CIFAR: &str = "figshare file API md5 for article 4724671, supplied equals computed, read 2026-10-29";
const ZENODO_NIMAGENET: &str = "Zenodo API md5 for record 6388221, read 2026-10-29";
const HF_FRED: &str = "Hugging Face LFS sha256 from the tree API of datasets/GabrieleMagrini/FRED, read 2026-10-29";
const TONIC_ECD: &str = "tonic/datasets/davisdataset.py md5 (github.com/neuromorphs/tonic); the publisher gives no checksum; not compared with a download";
const TONIC_ECD_OK: &str = "tonic/datasets/davisdataset.py md5 (github.com/neuromorphs/tonic); the publisher gives no checksum; matched the file downloaded on 2026-10-29";
const TONIC_MVSEC: &str = "tonic/datasets/mvsec.py md5 (github.com/neuromorphs/tonic); the publisher gives no checksum; not compared with a download";
const TONIC_MVSEC_OK: &str = "tonic/datasets/mvsec.py md5 (github.com/neuromorphs/tonic); the publisher gives no checksum; matched the file downloaded on 2026-10-29";
const S3_ETAG_M3ED: &str = "S3 ETag of the single-part object, equal to the md5 of the file downloaded on 2026-10-30; the publisher gives no checksum";
const TUM_VIE_GT: &str = "sha256 pinned from the download of 2026-10-30; 186987935 bytes, the Content-Length the server sends; the publisher gives no checksum";
const DSEC_GT: &str = "sha256 pinned from the download of 2026-10-30 from download.ifi.uzh.ch; the publisher gives no checksum";
const PIN: &str = "pinned from the first download on 2026-10-29; the publisher gives no checksum";
const PIN_1103: &str = "pinned from the first download on 2026-11-03; the publisher gives no checksum";
const EXACT_LISTS: &str = "pinned from the ExACT repository at commit d40c6b2ac3bd344f65548b056d2600456fe79bc0, downloaded 2026-11-03";
const ZENODO_EDAT24: &str = "Zenodo API md5 for record 10688518 (version 2), read 2026-11-03; all four zips matched the files downloaded on 2026-11-03";
const ZENODO_PEDRO: &str = "Zenodo API md5 for record 13331985, read 2026-11-03; info.txt and yolo.zip matched the files downloaded on 2026-11-03";
const PIN_OK: &str = "pinned from the first download on 2026-10-29 and matched by a fetch into an empty root on 2026-10-29; the publisher gives no checksum";
const ETRAM: &str = "sha256 from MANIFEST.tsv of a copy downloaded through the publisher form; the publisher gives no checksum";
const KDRIVE_N_CARS: &str = "sha256 pinned from the download of 2026-10-30 from the Prophesee kDrive share linked on prophesee.ai/dataset-n-cars-download; 299228901 bytes, the size the share lists; the publisher gives no checksum";
const NO_CHECKSUM_GEN1: &str = "Prophesee publishes no checksum for Gen1";
const NO_CHECKSUM_1MPX: &str = "Prophesee publishes no checksum for 1Mpx";
const KDRIVE_1MPX_MINI: &str = "sha256 pinned from the download of 2026-10-30 from the Prophesee kDrive mini-dataset share linked on docs.prophesee.ai/stable/datasets.html; the size the share lists; the publisher gives no checksum";

const TONIC_DVSLIP: &str = "tonic/datasets/dvs_lips.py md5 (github.com/neuromorphs/tonic); the publisher gives no checksum; matched the file downloaded on 2026-10-29";
const TONIC_3ET: &str = "tonic/datasets/threeET_eyetracking.py md5 (github.com/neuromorphs/tonic); the publisher gives no checksum; matched the file downloaded on 2026-10-29";
const ZENODO_VPR: &str = "Zenodo API md5 for record 4302805, read 2026-10-29; the same md5 is in tonic/datasets/visual_place_recognition.py for the six bags";
const ZENODO_VPR_OK: &str = "Zenodo API md5 for record 4302805, read 2026-10-29; the same md5 is in tonic/datasets/visual_place_recognition.py for the six bags; matched the file downloaded on 2026-10-29";
const ZENODO_EBBINNOT: &str = "Zenodo API md5 for record 4574759, read 2026-10-29";
const DRIVE_DDD20: &str = "sha256 pinned from the download of 2026-10-30 from the publisher Google Drive folder linked on sites.google.com/view/davis-driving-dataset-2020; the extracted rec1500314184.hdf5 matched md5 a5533ffe4b2cd4eed94b50032da2d4c6 from the publisher md5sums.txt";
const ZENODO_EBBINNOT_OK: &str = "Zenodo API md5 for record 4574759, read 2026-10-29; matched the file downloaded on 2026-10-29";
const NO_CHECKSUM_DDD20: &str = "the ETH Research Collection page for DDD20 gives no checksum; the md5sums.txt is inside the libdrive.ethz.ch share, which timed out on 2026-10-29";
const TONIC_POKER: &str = "tonic/datasets/pokerdvs.py md5 (github.com/neuromorphs/tonic) for pips_test.tar.gz; the file is served from the Tonic repository at commit d1f1ced331ad10093f8d496eded643b76044d7cb; the publisher gives no checksum; matched the file downloaded on 2026-10-29";
const HF_RAW2EVENT: &str = "Hugging Face LFS sha256 from the tree API of datasets/raw2event/raw2event at revision 5e6960ef9b9baf8868ba33fe430210275b791f89, read 2026-10-29; matched the file downloaded on 2026-10-29";
const ZENODO_GRIFFIN: &str = "Zenodo API md5 for record 3929689, read 2026-10-29; matched the file downloaded on 2026-10-29";
const ZENODO_EDHT21: &str = "Zenodo API md5 for record 4918320, read 2026-10-29; matched the file downloaded on 2026-10-29";
const ZENODO_REACH_OK: &str = "Zenodo API md5 for record 23019013, read 2026-10-30; matched the file downloaded on 2026-10-30";
const ZENODO_SEENIC: &str = "Zenodo API md5 for record 7370076, read 2026-10-29; matched the file downloaded on 2026-10-29";
const fn url(dataset: &'static str, split: &'static str, file_name: &'static str, url: &'static str, digest: Digest, digest_source: &'static str) -> Remote {
    Remote { dataset, split, file_name, source: Source::Url(url), digest: Some(digest), digest_source }
}

const fn manual(dataset: &'static str, split: &'static str, file_name: &'static str, page: &'static str, digest: Option<Digest>, digest_source: &'static str) -> Remote {
    Remote { dataset, split, file_name, source: Source::Manual(page), digest, digest_source }
}

pub const REGISTRY: &[Remote] = &[
    url("n-mnist", "train", "train.zip", "https://data.mendeley.com/public-files/datasets/468j46mzdv/files/39c25547-014b-4137-a934-9d29fa53c7a0/file_downloaded", Digest::Md5("20959b8e626244a1b502305a9e6e2031"), TONIC_NMNIST),
    url("n-mnist", "test", "test.zip", "https://data.mendeley.com/public-files/datasets/468j46mzdv/files/05a4d654-7e03-4c15-bdfa-9bb2bcbea494/file_downloaded", Digest::Md5("69ca8762b2fe404d9b9bad1103e97832"), TONIC_NMNIST),
    url("n-caltech101", "all", "Caltech101.zip", "https://data.mendeley.com/public-files/datasets/cy6cvx3ryv/files/36b5c52a-b49d-4853-addb-a836a8883e49/file_downloaded", Digest::Sha256("c70d387facd67f38f04a6f0afc4b1181416f2610cb924afa1f16fed99f7ebb9f"), MENDELEY_NCALTECH),
    url("n-caltech101", "annotations", "Caltech101_annotations.zip", "https://data.mendeley.com/public-files/datasets/cy6cvx3ryv/files/c4f823b9-37b1-4b2a-a251-21c8836e2826/file_downloaded", Digest::Sha256("fec7d47e86e2ed54f566d32a834204e6b5f7727b7844376ff930677ff971bc60"), MENDELEY_NCALTECH),
    url("dvs-gesture", "train", "ibmGestureTrain.tar.gz", "https://ndownloader.figshare.com/files/38022171", Digest::Md5("3a8f0d4120a166bac7591f77409cb105"), FIGSHARE_GESTURE),
    url("dvs-gesture", "test", "ibmGestureTest.tar.gz", "https://ndownloader.figshare.com/files/38020584", Digest::Md5("56070e45dadaa85fff82e0fbfbc06de5"), FIGSHARE_GESTURE),
    url("cifar10-dvs", "airplane", "airplane.zip", "https://ndownloader.figshare.com/files/7712788", Digest::Md5("0afd5c4bf9ae06af762a77b180354fdd"), FIGSHARE_CIFAR),
    url("cifar10-dvs", "automobile", "automobile.zip", "https://ndownloader.figshare.com/files/7712791", Digest::Md5("8438dfeba3bc970c94962d995b1b9bdd"), FIGSHARE_CIFAR),
    url("cifar10-dvs", "bird", "bird.zip", "https://ndownloader.figshare.com/files/7712794", Digest::Md5("a9c207c91c55b9dc2002dc21c684d785"), FIGSHARE_CIFAR),
    url("cifar10-dvs", "cat", "cat.zip", "https://ndownloader.figshare.com/files/7712812", Digest::Md5("52c63c677c2b15fa5146a8daf4d56687"), FIGSHARE_CIFAR),
    url("cifar10-dvs", "deer", "deer.zip", "https://ndownloader.figshare.com/files/7712815", Digest::Md5("b6bf21f6c04d21ba4e23fc3e36c8a4a3"), FIGSHARE_CIFAR),
    url("cifar10-dvs", "dog", "dog.zip", "https://ndownloader.figshare.com/files/7712818", Digest::Md5("f379ebdf6703d16e0a690782e62639c3"), FIGSHARE_CIFAR),
    url("cifar10-dvs", "frog", "frog.zip", "https://ndownloader.figshare.com/files/7712842", Digest::Md5("cad6ed91214b1c7388a5f6ee56d08803"), FIGSHARE_CIFAR),
    url("cifar10-dvs", "horse", "horse.zip", "https://ndownloader.figshare.com/files/7712851", Digest::Md5("e7cbbf77bec584ffbf913f00e682782a"), FIGSHARE_CIFAR),
    url("cifar10-dvs", "ship", "ship.zip", "https://ndownloader.figshare.com/files/7712836", Digest::Md5("41c7bd7d6b251be82557c6cce9a7d5c9"), FIGSHARE_CIFAR),
    url("cifar10-dvs", "truck", "truck.zip", "https://ndownloader.figshare.com/files/7712839", Digest::Md5("89f3922fd147d9aeff89e76a2b0b70a7"), FIGSHARE_CIFAR),
    url("n-imagenet-mini", "train", "train_Part_1.zip", "https://zenodo.org/api/records/6388221/files/train_Part_1.zip/content", Digest::Md5("18f67f7ee2c75787c3d5e8fea6c901d5"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "train", "train_Part_2.zip", "https://zenodo.org/api/records/6388221/files/train_Part_2.zip/content", Digest::Md5("953f3198f7590a1b3a21f1a6c487d427"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "train", "train_Part_3.zip", "https://zenodo.org/api/records/6388221/files/train_Part_3.zip/content", Digest::Md5("928d55a8a678a2accf7bb5f73bb46a0a"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "train", "train_Part_4.zip", "https://zenodo.org/api/records/6388221/files/train_Part_4.zip/content", Digest::Md5("c903e7f90905a6e70f8fbda3ec0e213a"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "train", "train_Part_5.zip", "https://zenodo.org/api/records/6388221/files/train_Part_5.zip/content", Digest::Md5("001d0c51a78611ed0cb1613247ae4968"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "train", "train_Part_6.zip", "https://zenodo.org/api/records/6388221/files/train_Part_6.zip/content", Digest::Md5("ec385c206ad44ea6070f3d55306e800c"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "train", "train_Part_7.zip", "https://zenodo.org/api/records/6388221/files/train_Part_7.zip/content", Digest::Md5("66f28e0b902a0bde1d1c7047ced3d852"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "train", "train_Part_8.zip", "https://zenodo.org/api/records/6388221/files/train_Part_8.zip/content", Digest::Md5("72ca3f8e4fd0e22d4e589015d11ab10c"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "train", "train_Part_9.zip", "https://zenodo.org/api/records/6388221/files/train_Part_9.zip/content", Digest::Md5("3541683ac1439bcf50e2888dbafe84ab"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "train", "train_Part_10.zip", "https://zenodo.org/api/records/6388221/files/train_Part_10.zip/content", Digest::Md5("c689bca9b08915c51a7ee01c09eacfb3"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "val", "mini_validation_split.zip", "https://zenodo.org/api/records/6388221/files/mini_validation_split.zip/content", Digest::Md5("5b45f99c53c4ce960f4052deefd7e1cc"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "lists", "train_list.txt", "https://zenodo.org/api/records/6388221/files/train_list.txt/content", Digest::Md5("4567a4018b1ac46c4cf69593b618342e"), ZENODO_NIMAGENET),
    url("n-imagenet-mini", "lists", "val_list.txt", "https://zenodo.org/api/records/6388221/files/val_list.txt/content", Digest::Md5("19e708a252ec81baa1a1b09a2c6c970b"), ZENODO_NIMAGENET),
    url("ecd", "boxes_6dof", "boxes_6dof.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/boxes_6dof.bag", Digest::Md5("c919cebc25e564935abfc0a3954bf016"), TONIC_ECD),
    url("ecd", "boxes_rotation", "boxes_rotation.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/boxes_rotation.bag", Digest::Md5("1ec1ef4f354ce1908ed091703c1f98d0"), TONIC_ECD),
    url("ecd", "boxes_translation", "boxes_translation.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/boxes_translation.bag", Digest::Md5("4fd11a69015022c72b375a4d000ee8cd"), TONIC_ECD),
    url("ecd", "calibration", "calibration.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/calibration.bag", Digest::Md5("6e67817c7b6d2e95ca5796e89d219bac"), TONIC_ECD),
    url("ecd", "dynamic_6dof", "dynamic_6dof.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/dynamic_6dof.bag", Digest::Md5("16e8cb3b151da15ff1fe6019b517e695"), TONIC_ECD),
    url("ecd", "dynamic_rotation", "dynamic_rotation.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/dynamic_rotation.bag", Digest::Md5("77a2b0a87582e10e702365a38dc0c93c"), TONIC_ECD),
    url("ecd", "dynamic_translation", "dynamic_translation.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/dynamic_translation.bag", Digest::Md5("2db36fd0c2945cbace48735f0416c506"), TONIC_ECD),
    url("ecd", "hdr_boxes", "hdr_boxes.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/hdr_boxes.bag", Digest::Md5("67661ed4b472189432e35e8849faf200"), TONIC_ECD),
    url("ecd", "hdr_poster", "hdr_poster.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/hdr_poster.bag", Digest::Md5("b59e37b616a3eda81184183b12b0dce5"), TONIC_ECD),
    url("ecd", "office_spiral", "office_spiral.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/office_spiral.bag", Digest::Md5("60fe934450c558aff90ff5ba6b370a05"), TONIC_ECD),
    url("ecd", "office_zigzag", "office_zigzag.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/office_zigzag.bag", Digest::Md5("3eba8fc8f42adbfd394b630852ce1f78"), TONIC_ECD),
    url("ecd", "outdoors_running", "outdoors_running.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/outdoors_running.bag", Digest::Md5("7db2de811cb22b71fa34abd4ab1bba6b"), TONIC_ECD),
    url("ecd", "outdoors_walking", "outdoors_walking.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/outdoors_walking.bag", Digest::Md5("2ef9b03c87d3c565d30211b7dcfaabc5"), TONIC_ECD),
    url("ecd", "poster_6dof", "poster_6dof.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/poster_6dof.bag", Digest::Md5("e42ef11f523a52f11921cdb4a0fca231"), TONIC_ECD),
    url("ecd", "poster_rotation", "poster_rotation.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/poster_rotation.bag", Digest::Md5("abcd843a894546775e5dda3560979edf"), TONIC_ECD),
    url("ecd", "poster_translation", "poster_translation.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/poster_translation.bag", Digest::Md5("bb6736c56ff38f07cbe72613b72d25ed"), TONIC_ECD),
    url("ecd", "shapes_6dof", "shapes_6dof.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/shapes_6dof.bag", Digest::Md5("9b9495ace2dd82881bcc5c0620dd595f"), TONIC_ECD),
    url("ecd", "shapes_rotation", "shapes_rotation.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/shapes_rotation.bag", Digest::Md5("ee436cfe74b545fa25a2534f3ef021df"), TONIC_ECD),
    url("ecd", "shapes_translation", "shapes_translation.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/shapes_translation.bag", Digest::Md5("2a805ba32671b237e4e13c023f276be9"), TONIC_ECD),
    url("ecd", "slider_close", "slider_close.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/slider_close.bag", Digest::Md5("9426bbb70334c7b849dd5dd38eb7f2a9"), TONIC_ECD),
    url("ecd", "slider_depth", "slider_depth.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/slider_depth.bag", Digest::Md5("b38a7a373f170f4b6aeca4f36e06f71a"), TONIC_ECD_OK),
    url("ecd", "slider_far", "slider_far.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/slider_far.bag", Digest::Md5("0f341da6aec0fd1801129e3d3a9981fa"), TONIC_ECD),
    url("ecd", "slider_hdr_close", "slider_hdr_close.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/slider_hdr_close.bag", Digest::Md5("34cc10dd212ca1fddd3a8584046d5d1c"), TONIC_ECD),
    url("ecd", "slider_hdr_far", "slider_hdr_far.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/slider_hdr_far.bag", Digest::Md5("c310f4f2d62cdf7b8d1c0a49315fb253"), TONIC_ECD),
    url("ecd", "urban", "urban.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/davis/urban.bag", Digest::Md5("c22db0b3ecbcbba8d282b0d8c3393851"), TONIC_ECD),
    url("mvsec", "outdoor_night1", "outdoor_night1_data.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_night/outdoor_night1_data.bag", Digest::Md5("534bea503649eeb2801316704d6ab041"), TONIC_MVSEC),
    url("mvsec", "outdoor_night1_gt", "outdoor_night1_gt.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_night/outdoor_night1_gt.bag", Digest::Md5("7e169e4048307e01f1a7ba5931ca7d4d"), TONIC_MVSEC),
    url("mvsec", "outdoor_night2", "outdoor_night2_data.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_night/outdoor_night2_data.bag", Digest::Md5("371ff73324ba94ecb368b4c220dc8e54"), TONIC_MVSEC),
    url("mvsec", "outdoor_night2_gt", "outdoor_night2_gt.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_night/outdoor_night2_gt.bag", Digest::Md5("d235d28f1c93203a1d7738f8e7a67ca3"), TONIC_MVSEC),
    url("mvsec", "outdoor_night3", "outdoor_night3_data.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_night/outdoor_night3_data.bag", Digest::Md5("fc40889a48de7b28e6e2506125b229ac"), TONIC_MVSEC),
    url("mvsec", "outdoor_night3_gt", "outdoor_night3_gt.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_night/outdoor_night3_gt.bag", Digest::Md5("2bbdffc94f8dd54f71486fcecfc82fe6"), TONIC_MVSEC),
    url("mvsec", "motorcycle", "motorcycle_data.bag", "https://visiondata.cis.upenn.edu/mvsec/motorcycle/motorcycle_data.bag", Digest::Md5("ae1d929563c63c4d15e0e3d3412d41c4"), TONIC_MVSEC),
    url("mvsec", "motorcycle_gt", "motorcycle_gt.bag", "https://visiondata.cis.upenn.edu/mvsec/motorcycle/motorcycle_gt.bag", Digest::Md5("bebf1cd58837abd1ca625ba219b47388"), TONIC_MVSEC),
    url("mvsec", "indoor_flying1", "indoor_flying1_data.bag", "https://drive.usercontent.google.com/download?id=13F4VebG2B4Ne6lFUykm3R6y7w2bnu56G&export=download&confirm=t", Digest::Md5("fd01f35eb52a754e8195d478ed2a00a2"), TONIC_MVSEC),
    url("mvsec", "indoor_flying1_gt", "indoor_flying1_gt.bag", "https://drive.usercontent.google.com/download?id=1NiUPybtBXCmWRlEFeehf_rurJjrqyNiI&export=download&confirm=t", Digest::Md5("277b97ad46f9dba3896f651ca47297aa"), TONIC_MVSEC),
    url("mvsec", "indoor_flying2", "indoor_flying2_data.bag", "https://drive.usercontent.google.com/download?id=1l0t0IR0v5K0bDhQeDsLS3TiYM6Zcg60w&export=download&confirm=t", Digest::Md5("015ac75086b248167e9602b72485e0eb"), TONIC_MVSEC),
    url("mvsec", "indoor_flying2_gt", "indoor_flying2_gt.bag", "https://drive.usercontent.google.com/download?id=1bAPmfwKO1-GvU4Avy_fz8oWyxhMGzd4e&export=download&confirm=t", Digest::Md5("3c7ba64cd7bede77b1809cc151e54ed2"), TONIC_MVSEC),
    url("mvsec", "indoor_flying3", "indoor_flying3_data.bag", "https://drive.usercontent.google.com/download?id=1c6Efo5fra7ny0mFjaqTLban1TUkmWcz0&export=download&confirm=t", Digest::Md5("fda3408d3c72b2d7445540e5bdbd6396"), TONIC_MVSEC),
    url("mvsec", "indoor_flying3_gt", "indoor_flying3_gt.bag", "https://drive.usercontent.google.com/download?id=1xpb_lrLRw8U93fvjoxIRnAn-1OQGK1yt&export=download&confirm=t", Digest::Md5("cae5648c84ec09d0316a8d4805dee62e"), TONIC_MVSEC),
    url("mvsec", "indoor_flying4", "indoor_flying4_data.bag", "https://drive.usercontent.google.com/download?id=1DcSGKQ05BwTnPvhonb2MSyFkro9dsXNA&export=download&confirm=t", Digest::Md5("30ba3a744dcd4408fc4102e88c636acc"), TONIC_MVSEC_OK),
    url("mvsec", "indoor_flying4_gt", "indoor_flying4_gt.bag", "https://drive.usercontent.google.com/download?id=14I8m2Jv7Y1-wvja5_wJ6kLDebzvqkcDt&export=download&confirm=t", Digest::Md5("f050c886fb34f3890fcf85680e267a21"), TONIC_MVSEC),
    url("mvsec", "outdoor_day1", "outdoor_day1_data.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_day/outdoor_day1_data.bag", Digest::Md5("7438c34b71d08ff38f52cef68834e9be"), TONIC_MVSEC),
    url("mvsec", "outdoor_day1_gt", "outdoor_day1_gt.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_day/outdoor_day1_gt.bag", Digest::Md5("36ec3dcd0a222c4c2102641a2dc91ff0"), TONIC_MVSEC),
    url("mvsec", "outdoor_day2", "outdoor_day2_data.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_day/outdoor_day2_data.bag", Digest::Md5("536d20bc59720b995df49f925f96b74d"), TONIC_MVSEC),
    url("mvsec", "outdoor_day2_gt", "outdoor_day2_gt.bag", "https://visiondata.cis.upenn.edu/mvsec/outdoor_day/outdoor_day2_gt.bag", Digest::Md5("69fb399411d7098b3e2cf3850f593e7b"), TONIC_MVSEC),
    url("fred", "train", "train/0.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/0.zip", Digest::Sha256("2eabdec62d6d1d6f5c32614af7276db84361006a61cd818120fd9f5da36c3555"), HF_FRED),
    url("fred", "train", "train/1.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/1.zip", Digest::Sha256("df224382bbe4419f80682297e89ad468c4979f93bb37677e4cdb4ef75ab6c718"), HF_FRED),
    url("fred", "train", "train/2.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/2.zip", Digest::Sha256("cffee8b73de72fd94577b35a50d1bf906c32d28a353bdd1ed876aca1c9ffbaa0"), HF_FRED),
    url("fred", "train", "train/3.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/3.zip", Digest::Sha256("ec13115e30527c51ce49839445db5272ff63932947e59965b4b8c720367fd74e"), HF_FRED),
    url("fred", "train", "train/4.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/4.zip", Digest::Sha256("800480151af6953b7510cd4ccc564209c99334d537ee8413c0532520b701fe3d"), HF_FRED),
    url("fred", "train", "train/5.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/5.zip", Digest::Sha256("fd7ff0a06a53b537134166e877505bdb8e4d10f7ec1fd8aedf858f5ee1749a87"), HF_FRED),
    url("fred", "train", "train/6.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/6.zip", Digest::Sha256("90f5e2edda7f81a5853d0a824b2c14fea8c29ad8a1b30941c5b493f289981fb1"), HF_FRED),
    url("fred", "train", "train/7.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/7.zip", Digest::Sha256("2bd7563617a9d49fecba5ed36df5f93f7269f0002a7f0c0a7ff45bcc20b4bf7c"), HF_FRED),
    url("fred", "train", "train/10.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/10.zip", Digest::Sha256("b56ccebb2f438689670c3c5596002ec6fe9c66ea8936423341f1b447d310f9b4"), HF_FRED),
    url("fred", "train", "train/11.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/11.zip", Digest::Sha256("1867200fb86117293da5e213fb9ec69503ce4b17bbc908fd7cd32f8fbea95658"), HF_FRED),
    url("fred", "train", "train/13.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/13.zip", Digest::Sha256("b36e8fb75182d5adaa34bdfc7d3097f28172b849e018dd8a71a77982732ea782"), HF_FRED),
    url("fred", "train", "train/14.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/14.zip", Digest::Sha256("3b3f453daa3d4c4ca4cc1b6fd8cf4e1fc73ad9892d7a588a77cc065d94e1b5e3"), HF_FRED),
    url("fred", "train", "train/15.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/15.zip", Digest::Sha256("8f8ae47d1d49adc29678e16901e439c22cee762aed59e75feb2ae690a07d61f5"), HF_FRED),
    url("fred", "train", "train/16.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/16.zip", Digest::Sha256("7dae4f4de47f1175834afe85b2106225b04b156494f9d27802ce627d4f844f61"), HF_FRED),
    url("fred", "train", "train/17.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/17.zip", Digest::Sha256("0b5f8b4bd373b240131147116a113b7d0b5b745ffcadfd25c476777c87e7a3b3"), HF_FRED),
    url("fred", "train", "train/18.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/18.zip", Digest::Sha256("75dd92eb5a15182c9b1bda7d063b85796cc0be8d438af99c05c0fadb70853143"), HF_FRED),
    url("fred", "train", "train/19.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/19.zip", Digest::Sha256("9b2fe13257d5a4483881678229562e93c8967df704ee34feca80c4003f5584b9"), HF_FRED),
    url("fred", "train", "train/22.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/22.zip", Digest::Sha256("3ffd4f8db7065152a5954e0015c053a657b5e463ebc1392db03f4d7059c11b7e"), HF_FRED),
    url("fred", "train", "train/23.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/23.zip", Digest::Sha256("a850b6232be5114cc48de5b3f1e650e8f5eb1ff85e02e3799c173095efb5aced"), HF_FRED),
    url("fred", "train", "train/24.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/24.zip", Digest::Sha256("ccc667d8b8e5afc0bad4c2823394f4ca2af64ea5ccd8bf6e6b259f125f4349d9"), HF_FRED),
    url("fred", "train", "train/25.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/25.zip", Digest::Sha256("e2dc350055a425cb829ba48ea5736ea34c53832bde9ff96eb7f59e26bf2c974a"), HF_FRED),
    url("fred", "train", "train/26.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/26.zip", Digest::Sha256("e32d07cb1f4cd692619ea05f2b5fcf4c70be5d34ad759ec3ede5fae390005059"), HF_FRED),
    url("fred", "train", "train/27.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/27.zip", Digest::Sha256("9a3b14b8c9ca305b3001ec509221f7844b77fcf71359b454dec3bf2222a098dd"), HF_FRED),
    url("fred", "train", "train/28.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/28.zip", Digest::Sha256("3a07e3b6baaa379415e3ef3c3250c9cab9e6d14e12aabb174b1076aeea398964"), HF_FRED),
    url("fred", "train", "train/30.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/30.zip", Digest::Sha256("f105d245b89becee898c1f38dba692fb71ca625bd36ef74c8d48bc74bd1f0af6"), HF_FRED),
    url("fred", "train", "train/31.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/31.zip", Digest::Sha256("11af23d7334ac79710f0a5d9c2232f3d99480641906c72da0f022e0c477f162d"), HF_FRED),
    url("fred", "train", "train/32.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/32.zip", Digest::Sha256("9545392a55414807398cbaf94115e297390fa0a87e147224f57f905a73db2d2f"), HF_FRED),
    url("fred", "train", "train/33.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/33.zip", Digest::Sha256("20634294ff18b2469a4b8315ad875763406aa93e39e3182771cddb9765701632"), HF_FRED),
    url("fred", "train", "train/35.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/35.zip", Digest::Sha256("647cf6b40815008c93a3f4a11b1615abb34ac22b604fdebe15b85fc7e9c6b40c"), HF_FRED),
    url("fred", "train", "train/36.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/36.zip", Digest::Sha256("14b1a5d2aa5375d4f7d00ac8aae9ea5b116e0dd1212b80e27bd7c6c8a2029ce0"), HF_FRED),
    url("fred", "train", "train/37.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/37.zip", Digest::Sha256("830e87010ba5f92108199b7c09acd46197ce4fe5dc58999b040ad25c3e642363"), HF_FRED),
    url("fred", "train", "train/38.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/38.zip", Digest::Sha256("2d3d16288cf0ef69453cda956f11e1a0dd0e1d6a7eeef682c11d42e2717d43e5"), HF_FRED),
    url("fred", "train", "train/40.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/40.zip", Digest::Sha256("586a5d7658e9c450fd5a8865fdef21d74c3b02060d062a3297e13a3c284ec686"), HF_FRED),
    url("fred", "train", "train/42.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/42.zip", Digest::Sha256("59f057ba3311bcf45ba41dca91b32ce7bdedbb8626a4d825b971c999df0a183f"), HF_FRED),
    url("fred", "train", "train/43.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/43.zip", Digest::Sha256("eedc550f9e76d057daada4c478fd1f1c63c7049b250e5cff615d6872b151ca81"), HF_FRED),
    url("fred", "train", "train/44.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/44.zip", Digest::Sha256("1d1484ff096d207a6cd52e67afb42b130adc048bd1065f769b149dccda5cfe09"), HF_FRED),
    url("fred", "train", "train/45.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/45.zip", Digest::Sha256("f48992c50f3d9bb6f88b478df900701c7d4e130f834708b71bcca24d7a7b040e"), HF_FRED),
    url("fred", "train", "train/47.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/47.zip", Digest::Sha256("2b87c47a2848930640f11cdfe173b94a9375ae57f68f3915221b6f37391e0d3e"), HF_FRED),
    url("fred", "train", "train/48.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/48.zip", Digest::Sha256("e445c6da8596d31f3eaab9f45bdda19d8dd406738ce8f6b8785022628e40af9c"), HF_FRED),
    url("fred", "train", "train/49.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/49.zip", Digest::Sha256("744511156968203a5bca7cce31499f233322528f6508f89a291ff5d1267d0a7a"), HF_FRED),
    url("fred", "train", "train/50.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/50.zip", Digest::Sha256("e5cede0d3a0c1755074b2d2d122850951e75005b9dd39a50b2c13240f4f61831"), HF_FRED),
    url("fred", "train", "train/52.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/52.zip", Digest::Sha256("20c500e6383b82f38a0a992fbb625a73454d3b398f396859aba6e5b3275abcff"), HF_FRED),
    url("fred", "train", "train/53.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/53.zip", Digest::Sha256("5d33806fc21734bfc5bae0226a98080b95eb8110b953059902faa770d4281af0"), HF_FRED),
    url("fred", "train", "train/54.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/54.zip", Digest::Sha256("f22c022ebdad3825dd2f9f21188f600dbf9a24fde99e0b9941709031a53ac2dd"), HF_FRED),
    url("fred", "train", "train/55.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/55.zip", Digest::Sha256("063b6a10c9ded6bca1b1bf1ca781aa8fcc65ecdbf834c1eb3fe2056e6b1cb603"), HF_FRED),
    url("fred", "train", "train/56.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/56.zip", Digest::Sha256("d6f1a8821b7902a6c4cf96c6e56164ed7c8b9beb91fd545f7c26f11118bf879f"), HF_FRED),
    url("fred", "train", "train/57.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/57.zip", Digest::Sha256("b9c6f31fecd197d2a5aeda54eb5c61343e044a5645c20ce4016ad4ab5273a531"), HF_FRED),
    url("fred", "train", "train/58.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/58.zip", Digest::Sha256("d845f67de4d3ce2a3aa9fb5a8852311fb154d28afda7f0fb51bca49d0fadd304"), HF_FRED),
    url("fred", "train", "train/59.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/59.zip", Digest::Sha256("b09fe02f512fdba92215b1b94f010ffdf5dc4e38337db3b049c8dc1e1b24fdd6"), HF_FRED),
    url("fred", "train", "train/61.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/61.zip", Digest::Sha256("9f6391bfa7489c9ee484db5708d1a2fc9bb10b4f40a8980aa566d16a80f60fcd"), HF_FRED),
    url("fred", "train", "train/62.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/62.zip", Digest::Sha256("5f89edcd3edc5d33da64a870a13d3835511e0686dad0e81b67719c0ead96c330"), HF_FRED),
    url("fred", "train", "train/66.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/66.zip", Digest::Sha256("8e9fe9a6d9e747cc34b9ae530f0d812dcc170f0badbc4d0104a2e6c194ea5d43"), HF_FRED),
    url("fred", "train", "train/67.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/67.zip", Digest::Sha256("746065def15d92fa3b3205837d9c40d084dd30b79b2257e956806c7571611230"), HF_FRED),
    url("fred", "train", "train/68.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/68.zip", Digest::Sha256("623da9633fc73f25f67d43899ebc875b7c455d8c131856e877d30b32d33023b3"), HF_FRED),
    url("fred", "train", "train/69.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/69.zip", Digest::Sha256("dc2bbc1472bd5fa481fd08c8ef422360141dae36eb7a97a68108290612cae95d"), HF_FRED),
    url("fred", "train", "train/70.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/70.zip", Digest::Sha256("982e6fb242c796771a39d05c0bb72409f30857ee683be5637d12687eab49f9b7"), HF_FRED),
    url("fred", "train", "train/71.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/71.zip", Digest::Sha256("1d20c42f92fb0fdb5d799d702aa21cc540df369ed8807502f61f1625fb8ab039"), HF_FRED),
    url("fred", "train", "train/72.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/72.zip", Digest::Sha256("cb5b0951ad013f34cf19a8314be62e7b37d84d65d44d78eb6d745f1d6ba0bc4a"), HF_FRED),
    url("fred", "train", "train/73.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/73.zip", Digest::Sha256("26376e1336446f4948691cd7bea7bebb22f4705886957b7369118bf90809d4dc"), HF_FRED),
    url("fred", "train", "train/74.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/74.zip", Digest::Sha256("9eac73f2a928d7d4bd475a9d1f4461612f42d1f77f1344243051a294383adae0"), HF_FRED),
    url("fred", "train", "train/75.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/75.zip", Digest::Sha256("37f538d379faa127fe1867ebc200286e20f3c6a6e758a5e162d4b168cdd6f1f8"), HF_FRED),
    url("fred", "train", "train/76.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/76.zip", Digest::Sha256("2f3eefa8fd451de95366fa528ffa269fdcd955b8425233865a34c248f359344e"), HF_FRED),
    url("fred", "train", "train/77.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/77.zip", Digest::Sha256("9d24524fabb160425b1a482b80afa395bffe2451c0757daabcbbfd84c3d745cb"), HF_FRED),
    url("fred", "train", "train/78.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/78.zip", Digest::Sha256("44ad88108d1f4b6ac63796a39b9a3490c759c780b0359e16da541214558a8f87"), HF_FRED),
    url("fred", "train", "train/79.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/79.zip", Digest::Sha256("299a06e516d1c1b8d0d56d660653e8e65807299fa96d24abe38df670948121f1"), HF_FRED),
    url("fred", "train", "train/81.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/81.zip", Digest::Sha256("b630aaf9237321cf0e4f6077a795cbf077495cc5e7a2edd08974f7ea95ee2964"), HF_FRED),
    url("fred", "train", "train/82.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/82.zip", Digest::Sha256("817590eac3870489aa1a55a6b01ff7daad344f3394a65533c27ddf1d0e5bee6d"), HF_FRED),
    url("fred", "train", "train/84.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/84.zip", Digest::Sha256("50ff1efab97503bf4f795f5d0351db5cc85e8e5e390c608c9e978ba66b7478c3"), HF_FRED),
    url("fred", "train", "train/85.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/85.zip", Digest::Sha256("716bc91c7990b2ea98a3d71d275257773635676ff9360dcbcce54f17ffb612a0"), HF_FRED),
    url("fred", "train", "train/86.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/86.zip", Digest::Sha256("0d2b86c7e9f87dd56c338cdb5437e1bc97e9e39ba819b03ad769f6792d26976d"), HF_FRED),
    url("fred", "train", "train/87.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/87.zip", Digest::Sha256("1428dbf521c0f732f5ca852f4776002baa9285c414d4706bb4dfdcb5a72e59fc"), HF_FRED),
    url("fred", "train", "train/88.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/88.zip", Digest::Sha256("f2d02dc7f95edda35915ec2a94f5e935f6cbfae7c7c97d4308b2ccf10760ec9d"), HF_FRED),
    url("fred", "train", "train/89.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/89.zip", Digest::Sha256("20be1e42b3b9d9e8ca9255d894073199a22ed3729b4727e6d1deb6cb9371442b"), HF_FRED),
    url("fred", "train", "train/91.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/91.zip", Digest::Sha256("1b0e668ca80a8c848e87fda26b67dbdb0c30dcb5d88397854f742e529a2cfdb4"), HF_FRED),
    url("fred", "train", "train/92.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/92.zip", Digest::Sha256("f14a69c4e9081c4ef7cb53e88873d564cf25160515df867477aeb9c5066da934"), HF_FRED),
    url("fred", "train", "train/94.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/94.zip", Digest::Sha256("34a525eeb8ac7b1ee8ab6dce8a635993209db9bf558d673955833a2d401cb8c9"), HF_FRED),
    url("fred", "train", "train/95.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/95.zip", Digest::Sha256("605c67ce8f5273dfbd12bb44d54f3282b95b0abadc0b3379ea1b0593d9ca75a3"), HF_FRED),
    url("fred", "train", "train/96.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/96.zip", Digest::Sha256("46f5de4e8bba568e67c4c1c72b8e770c3c2d6eba713c94ce581e33f636fb6e0e"), HF_FRED),
    url("fred", "train", "train/97.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/97.zip", Digest::Sha256("fb3a67af6b07614c2770a1f37f7f59403dd5f85f9a74998ee2cf43c71e19a455"), HF_FRED),
    url("fred", "train", "train/98.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/98.zip", Digest::Sha256("7d9dbfdc1db8c4b92a76dab5f2daa0e81d09bbb0b4d038de5c1a4d5220f8f366"), HF_FRED),
    url("fred", "train", "train/99.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/99.zip", Digest::Sha256("b1669b1503a7138d391a01a56d0b85ea3a0ddac7443ff36d51f8f3dd589502de"), HF_FRED),
    url("fred", "train", "train/100.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/100.zip", Digest::Sha256("8a9e35382dfad199f286286a65e11e8792ce109e0bf4bc81798b93d90acd94f1"), HF_FRED),
    url("fred", "train", "train/101.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/101.zip", Digest::Sha256("d9e289ba8995c0c7406fdb814cef8f55884fcd153257e60a1bfa981ada1c9907"), HF_FRED),
    url("fred", "train", "train/102.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/102.zip", Digest::Sha256("172c0aea9c063630f0f6c561e0e14c6af0e4f2c7be75dd1d127ef2166168c08e"), HF_FRED),
    url("fred", "train", "train/103.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/103.zip", Digest::Sha256("007a418506d45440be7d6cc33d3edf963f71b9ebb782fbcaf3a92d270e45f5c9"), HF_FRED),
    url("fred", "train", "train/104.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/104.zip", Digest::Sha256("a51e4863891a0f8c1535a21f0364bd91905617083f586007e6ff04346cfce3e6"), HF_FRED),
    url("fred", "train", "train/105.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/105.zip", Digest::Sha256("a49109df45bcb3b3248a612a80902fd25244bb214b5f68b86923edd5ccedb669"), HF_FRED),
    url("fred", "train", "train/106.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/106.zip", Digest::Sha256("ac5a206213962300566b29e52d3f4065eb90d568dc62d746d0d102f7b4d3b5b0"), HF_FRED),
    url("fred", "train", "train/107.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/107.zip", Digest::Sha256("24f7768302a6bc1266cca41a238ef50abacd4c3bcd5d133379da942b08eb45b1"), HF_FRED),
    url("fred", "train", "train/108.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/108.zip", Digest::Sha256("c6d27f28fc0e46b3142076f1d8616404230fe6f8d9fd351f359d929ee0c6f28d"), HF_FRED),
    url("fred", "train", "train/109.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/109.zip", Digest::Sha256("1f8418e897d84237b83f9380611089926a12afb795e4ec1e7fd0526a2e30a4e1"), HF_FRED),
    url("fred", "train", "train/112.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/112.zip", Digest::Sha256("caa4ccd0b3e13ec5dc234890faed73457c4797edcad57e644e587c5ed4d7a8c6"), HF_FRED),
    url("fred", "train", "train/113.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/113.zip", Digest::Sha256("5683e747b132c6bdeabecc729480dbc0532553cd3e1d140a0f24c32fb12415dd"), HF_FRED),
    url("fred", "train", "train/116.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/116.zip", Digest::Sha256("0f7c117da1ae8925969ee3836c2b51ade5b00a18927aeaf64a9ae8b816a45bf1"), HF_FRED),
    url("fred", "train", "train/117.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/117.zip", Digest::Sha256("b6ce6c1d32b2819bc96c6fd045fba7844c927caaa20cd6ea564399cb93ab19f6"), HF_FRED),
    url("fred", "train", "train/118.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/118.zip", Digest::Sha256("2ee33861916aa5388370df8256b10cf6cb10f7ad63b52307e7265798a48c116b"), HF_FRED),
    url("fred", "train", "train/119.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/119.zip", Digest::Sha256("7a9e372950b53723f62dfbee8fb35eaf8d4b1d926ac7c2ce27b795c0c190f232"), HF_FRED),
    url("fred", "train", "train/120.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/120.zip", Digest::Sha256("3f68bb3e1aa8816c5eb80e49702b7f5f63852c19647f2f1d847a7dd4b825a4c6"), HF_FRED),
    url("fred", "train", "train/121.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/121.zip", Digest::Sha256("6bdbbf9d611ee65d6b4c2c426b65e757af66dc1d36fdd4c17a285193b7061c14"), HF_FRED),
    url("fred", "train", "train/122.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/122.zip", Digest::Sha256("46b4e67af1d4bb0fcce772a316cda9ff84cfa2f6d455925bbf05f991601e04a7"), HF_FRED),
    url("fred", "train", "train/123.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/123.zip", Digest::Sha256("209f9fcb5c40ebeeb75235402aa0357fbdf2c325ceb25c1f89472dc9bfe25d25"), HF_FRED),
    url("fred", "train", "train/124.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/124.zip", Digest::Sha256("b7b42dd4851a6ca40222907b8e75284be23365d713b25da2ee293e2a5202c635"), HF_FRED),
    url("fred", "train", "train/125.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/125.zip", Digest::Sha256("0bb3f2dde3d6d431d91b4db5fdf04eb2ea97f7c8f2d85313be32fc4706447ee8"), HF_FRED),
    url("fred", "train", "train/126.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/126.zip", Digest::Sha256("8914ac0499cdde97e9ae6791f5843a84a63905af489f558d1de737d51028b0a5"), HF_FRED),
    url("fred", "train", "train/130.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/130.zip", Digest::Sha256("1b58771e793e9785c7182c86a7cf5b6d7bfda12d2a490ac4061544b8070b11d2"), HF_FRED),
    url("fred", "train", "train/131.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/131.zip", Digest::Sha256("2106e810d2533b349b778ced0f21995b887bee18da427e77196c157649c9246f"), HF_FRED),
    url("fred", "train", "train/132.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/132.zip", Digest::Sha256("025ccc0ff68cf580e0df7a08bea2f7faab7e5e9fc61636811cae687b0950e3e6"), HF_FRED),
    url("fred", "train", "train/133.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/133.zip", Digest::Sha256("c1f8bcc91914e8fe0e9e965b505b9f6c707db2fb5a5a071410aa932a8f5b6d77"), HF_FRED),
    url("fred", "train", "train/134.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/134.zip", Digest::Sha256("175811a7d592402cdefe22cf787d9b252cc2a766468852228777a1040a91c3df"), HF_FRED),
    url("fred", "train", "train/135.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/135.zip", Digest::Sha256("769804763e6c1b1397159f4afa43c4b347e79975627c7b86b934ea475c47d4f3"), HF_FRED),
    url("fred", "train", "train/136.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/136.zip", Digest::Sha256("9a51099717bde68dd99740383724c783e3bfe9b9c51f53c3d5f672b7cca4cc3c"), HF_FRED),
    url("fred", "train", "train/137.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/137.zip", Digest::Sha256("81446b7f3cda136d339346c06eea17d255cb2745f90e2f8de5f0e998aa3a3332"), HF_FRED),
    url("fred", "train", "train/140.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/140.zip", Digest::Sha256("ccc1116113e605a3dd6b4a9ca8611510aabc67524706f24775aee73af3485e62"), HF_FRED),
    url("fred", "train", "train/141.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/141.zip", Digest::Sha256("370443d42572409c284e9d972967688ecadba4574d1c91393d16d66dc571b801"), HF_FRED),
    url("fred", "train", "train/143.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/143.zip", Digest::Sha256("4a79ab82aeb8507fb1397daa652e66bb85b6b381fc1dac75ff1ff07debc59019"), HF_FRED),
    url("fred", "train", "train/144.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/144.zip", Digest::Sha256("0c7f3997f90bcfc4adbf7038b3248a9d37fbe986eb1202117c300b15c4f51619"), HF_FRED),
    url("fred", "train", "train/145.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/145.zip", Digest::Sha256("17dac6b204725d44e986e896e74e7155d2249051c89730d8bd5bc97d1f6e1294"), HF_FRED),
    url("fred", "train", "train/146.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/146.zip", Digest::Sha256("51d0a9d80381f0fbb3de9b11b89e68b0df47b22f7846845809a051834492ff5e"), HF_FRED),
    url("fred", "train", "train/147.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/147.zip", Digest::Sha256("795e1cd6bbc1ff0b10685013de2113ebf4186991e4fc850c574b5bcccefacda7"), HF_FRED),
    url("fred", "train", "train/148.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/148.zip", Digest::Sha256("b94d90d24967ae5f7e34dee229daa3514f2075ecc67a7df7c953bad6aad8f02d"), HF_FRED),
    url("fred", "train", "train/149.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/149.zip", Digest::Sha256("3048bbe34d146953a893314e9b52b634bff411983c665a545c6f481fe0cc9454"), HF_FRED),
    url("fred", "train", "train/150.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/150.zip", Digest::Sha256("97e289443ed2b77146fb68908bca8af19c9f60903813c823389d7fffe8d7a803"), HF_FRED),
    url("fred", "train", "train/151.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/151.zip", Digest::Sha256("0203b0d4964f6c0ca3121ba3eade2f5755008dd18d73e44900ff8786622f43ab"), HF_FRED),
    url("fred", "train", "train/155.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/155.zip", Digest::Sha256("9d0533167668c8fed131f5e83713f47f3023c5f59f977b1af9d9e6cf7f411a97"), HF_FRED),
    url("fred", "train", "train/156.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/156.zip", Digest::Sha256("a7c849b39758f9c9796e26654d3e6aa65fcaf328c3dd6e2a3095c730e017fd74"), HF_FRED),
    url("fred", "train", "train/157.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/157.zip", Digest::Sha256("ac1972a1124c28d51512fe1cc880fea657acfc6c1a7447a42a5b7554b23f75b3"), HF_FRED),
    url("fred", "train", "train/158.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/158.zip", Digest::Sha256("6947c01b76dcefa98e6a252ccc719d297eba1d428860eac8e0676c77388b8a73"), HF_FRED),
    url("fred", "train", "train/159.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/159.zip", Digest::Sha256("2e4b66ce0e021ef895e8121d8f27267e3f164a4cab416dcf90dd87b0e9c3d24f"), HF_FRED),
    url("fred", "train", "train/160.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/160.zip", Digest::Sha256("443187bfe86e953a251513e1e572e490177f545d8675e4ca0cf9dce0c8f41e86"), HF_FRED),
    url("fred", "train", "train/161.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/161.zip", Digest::Sha256("5fd947c0b99be08892b39fb418333ae05329f591c545a191362686708605c77a"), HF_FRED),
    url("fred", "train", "train/164.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/164.zip", Digest::Sha256("3c33d41044fd2ff897c2474184344554d9678ee3c7c111d5a0659a05e6276ead"), HF_FRED),
    url("fred", "train", "train/165.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/165.zip", Digest::Sha256("5906ca81b1b510b2389606e9e54fb4fa424e2fe04d29df8276ef9dbb9e796a8b"), HF_FRED),
    url("fred", "train", "train/166.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/166.zip", Digest::Sha256("a29d4623b75f83cdffad988c55aa38415baa95490b69070f2f4c0c422e92f304"), HF_FRED),
    url("fred", "train", "train/168.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/168.zip", Digest::Sha256("ea8b4aadf4cd0cafd97940a2ee1dc30e28280a0c5029675e0ca79bf1cf781d66"), HF_FRED),
    url("fred", "train", "train/169.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/169.zip", Digest::Sha256("b23572d2ba2e7831e2654d924fe15637619430b201422c41d91a294578d2bc9a"), HF_FRED),
    url("fred", "train", "train/170.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/170.zip", Digest::Sha256("c79ce2e5291150d833bc4eb1e77ef0e0ee11e67711716030cad85d70a0e6f924"), HF_FRED),
    url("fred", "train", "train/171.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/171.zip", Digest::Sha256("90325116d16955a96514c0b6afbf0bb1d4d281fea404717c9ea67b667fb8fcac"), HF_FRED),
    url("fred", "train", "train/172.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/172.zip", Digest::Sha256("521964e9498d7152b5a1da15497db6d6b252bd9951932bdd49e9b40d7a2aecca"), HF_FRED),
    url("fred", "train", "train/173.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/173.zip", Digest::Sha256("ab8806c7de79191c7d7d7711f22a340ad33de10f511ca267cf3efee305472358"), HF_FRED),
    url("fred", "train", "train/174.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/174.zip", Digest::Sha256("ef6d06548b8f9e3a5191ec21d5955dcdb5130347632dfe400746f57681210d55"), HF_FRED),
    url("fred", "train", "train/175.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/175.zip", Digest::Sha256("42adfe07876c1f6631af2679484c62f0cb5356481abb228f7c34fdfb763aa50c"), HF_FRED),
    url("fred", "train", "train/176.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/176.zip", Digest::Sha256("298fb45f8cda2f6788a7eecdb76cd5b7ec1f5457fabb9133d4f59340c460b7dc"), HF_FRED),
    url("fred", "train", "train/177.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/177.zip", Digest::Sha256("139811f4f921dc240ffa95c2b6200b03146a91b0ecc8f8af0a9626388c6c06e9"), HF_FRED),
    url("fred", "train", "train/180.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/180.zip", Digest::Sha256("05f55ffef1871bab6da410b7ec04c3e48d14b2296ac2c35679ae42448f32fc41"), HF_FRED),
    url("fred", "train", "train/181.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/181.zip", Digest::Sha256("671a9645479ef8bbbd7a45f098edd818a8fc902e57bd78fd5857ff6273e24059"), HF_FRED),
    url("fred", "train", "train/182.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/182.zip", Digest::Sha256("72f0a6d13fd813dc66d2fa1e9c91a3191e9619b51dc01949f9c3016cf8d8c186"), HF_FRED),
    url("fred", "train", "train/183.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/183.zip", Digest::Sha256("cc1654d18bed9c738f42f5913e73636278f5f8f7294a0dfede4b5dabd4672aa7"), HF_FRED),
    url("fred", "train", "train/184.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/184.zip", Digest::Sha256("eb4a18161e91933784236017264ca883d57ef81ab9567e69921034e7e5c9f527"), HF_FRED),
    url("fred", "train", "train/185.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/185.zip", Digest::Sha256("8bdff96ed9b44562b6a1efd3c28d6e634c06b30a5769e7af9b09bdacfb4ac07e"), HF_FRED),
    url("fred", "train", "train/186.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/186.zip", Digest::Sha256("d82b8091365b00bc8f8c4ad6298059edce8672f5d97216ee4e1fb39864624d39"), HF_FRED),
    url("fred", "train", "train/188.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/188.zip", Digest::Sha256("c9d7d9e33096eb5f3cb4652f6678b97da1664c189a1640fa5393ddf6fdb73dc4"), HF_FRED),
    url("fred", "train", "train/189.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/189.zip", Digest::Sha256("81a69f3a551a98d4314720361f030605af6603618888a50d79288e5385aa211f"), HF_FRED),
    url("fred", "train", "train/190.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/190.zip", Digest::Sha256("a961a0672f8124b9d88b5e6c59a8b7a49233421a4a40b673f03e988f3e29180c"), HF_FRED),
    url("fred", "train", "train/191.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/191.zip", Digest::Sha256("a7121378523ca89cf968888583c725b888b0074c2c90e00d99f037e878050a1a"), HF_FRED),
    url("fred", "train", "train/192.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/192.zip", Digest::Sha256("4aa626963aab5c5838756d7c5e15386ccef0b0543cac1a0ca808be617c58070e"), HF_FRED),
    url("fred", "train", "train/193.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/193.zip", Digest::Sha256("2eb77d42e968289250cfa9368c8855dcc7e76d017c9e7b0f42b5f003e342df89"), HF_FRED),
    url("fred", "train", "train/197.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/197.zip", Digest::Sha256("566084802a94a76221a2cdbd0b99759ae948320e1b3499d16e5b42a850c2e3d4"), HF_FRED),
    url("fred", "train", "train/198.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/198.zip", Digest::Sha256("249949d1d9fc9594ee58e3e61ca11ae4d3c5ca489b0cfe196748b039aa51310a"), HF_FRED),
    url("fred", "train", "train/199.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/199.zip", Digest::Sha256("fb8558c254ead78ccd22869bb35424d8281aec988931e4bbdfc5616aae8e57ec"), HF_FRED),
    url("fred", "train", "train/200.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/200.zip", Digest::Sha256("fd18ec7b8f3425fef98aa468647f4d475f2181c0c68e3491ceae689d3a4887ba"), HF_FRED),
    url("fred", "train", "train/201.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/201.zip", Digest::Sha256("fd165c132d1161c390c1ab78944e9ee2899a97917bfdd939b82635b1f3fca784"), HF_FRED),
    url("fred", "train", "train/203.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/203.zip", Digest::Sha256("d9678557eaec7fcd29a094e91e96d98afe8a6ff893ccfbacb05954d4215d4804"), HF_FRED),
    url("fred", "train", "train/204.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/204.zip", Digest::Sha256("555b2dcbb60f51294d7707d3d45e13b441275f03eb670f5181c47de982c68c7f"), HF_FRED),
    url("fred", "train", "train/205.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/205.zip", Digest::Sha256("4360a76d85553f49e3959ea931b007e3bd15cdc2b9a068df32e34ab10d80cfed"), HF_FRED),
    url("fred", "train", "train/206.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/206.zip", Digest::Sha256("00ba756adc071815a983c7ec264401eec4d1599f39c645b99b7c3c44ef35ebaa"), HF_FRED),
    url("fred", "train", "train/207.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/207.zip", Digest::Sha256("c36c92093d8886e567da1cbec513138cb7246b89455433d89568e24b04340617"), HF_FRED),
    url("fred", "train", "train/208.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/208.zip", Digest::Sha256("6d0e201f07c3f52228cfcccdabeb6c971b99e7abcba998954b0a38652b49c95b"), HF_FRED),
    url("fred", "train", "train/209.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/209.zip", Digest::Sha256("9c32e8ae668311c1e1f5fd64ee0bd6b4814d3ae82185a151deb19c6b015b3c02"), HF_FRED),
    url("fred", "train", "train/211.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/211.zip", Digest::Sha256("7794c7478e8c520e6d68d2a82d8d444840c2290d437bffb931ba5149fbd1bdeb"), HF_FRED),
    url("fred", "train", "train/212.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/212.zip", Digest::Sha256("418d9f78343148f686abc06b2747cca731aae2757aebc8a3175fb6a233bccb76"), HF_FRED),
    url("fred", "train", "train/213.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/213.zip", Digest::Sha256("dd0ae4edc38a04b511dfc3d6fc25fbff859a8c97fc17b3472b31b68c6834966a"), HF_FRED),
    url("fred", "train", "train/214.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/214.zip", Digest::Sha256("17ba2ce8bd4b496bb2f02b9eaa197fa8a6a14c7e65e317eb8fd19b7a178e359b"), HF_FRED),
    url("fred", "train", "train/215.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/215.zip", Digest::Sha256("9f0b4a7a713fa339c644f5e07d4012e3d2e5e94499fe2a2413c02c30fd5eafae"), HF_FRED),
    url("fred", "train", "train/216.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/216.zip", Digest::Sha256("a7c56647185f15504d81f5a20b3b6a5364bf3c6e8dffa96b745c78b2316e8afe"), HF_FRED),
    url("fred", "train", "train/218.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/218.zip", Digest::Sha256("260e9914c68344ecd8d52c7ef151abaab65997ec910dfc4abc6e82970a1a11fd"), HF_FRED),
    url("fred", "train", "train/220.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/220.zip", Digest::Sha256("6298d87ef6bab87e25e8707f8f2d99bfb5f5465a7fde2e4b3fbedd8b6e4d2bf1"), HF_FRED),
    url("fred", "train", "train/221.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/221.zip", Digest::Sha256("03dd7c7c6df0dfcd72bd558b9f96914d5aa944c53bfb50ba9782e3b28fcfddce"), HF_FRED),
    url("fred", "train", "train/222.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/222.zip", Digest::Sha256("846b47d6763386d17466ee76a9bef1674224073b569a303664aa6418fcf96262"), HF_FRED),
    url("fred", "train", "train/224.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/224.zip", Digest::Sha256("fcf9a745ba56a95ba70f301f3952a97b6ae252f5f75aa422817520bfc9f7860b"), HF_FRED),
    url("fred", "train", "train/225.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/225.zip", Digest::Sha256("cbe35a74320df2431a6572a847a06cdae17e58aa84d85654b3868882bcab70d2"), HF_FRED),
    url("fred", "train", "train/226.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/226.zip", Digest::Sha256("95231619b9b009e77eec75ade182067614f49bf4116383c1dd0333b02e2ead58"), HF_FRED),
    url("fred", "train", "train/227.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/227.zip", Digest::Sha256("e9ac505869edccda4ac53a3848db8f69ec43cf660b59e126f9f2dac5f0a463e2"), HF_FRED),
    url("fred", "train", "train/228.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/228.zip", Digest::Sha256("d6a41ab33c84486ad164ccd3f71f3bfad025979cfdcae65b04f4c51f314af100"), HF_FRED),
    url("fred", "train", "train/229.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/train/229.zip", Digest::Sha256("35cd0f07f85116d30e9fcb31eaa0e116d35885775f8ccab8c7f7ddb1fe818e82"), HF_FRED),
    url("fred", "test", "test/8.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/8.zip", Digest::Sha256("f7c24123f0b234a3f13412ff52129a4319fbac0ac46b132b1c703f01d9230d95"), HF_FRED),
    url("fred", "test", "test/9.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/9.zip", Digest::Sha256("3ce19a7c8a72a4336273970aa80afd1fcdf4292515dda37e4b077f2409fb0603"), HF_FRED),
    url("fred", "test", "test/12.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/12.zip", Digest::Sha256("acdf78df32033cba46b65e884e4ccf8e19039ce58fd31694ee108d9c68be4b51"), HF_FRED),
    url("fred", "test", "test/20.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/20.zip", Digest::Sha256("e4e4d29b620e51a03602e661eae6dba6daedcb349f5e28f5c10749f9d4a3cff5"), HF_FRED),
    url("fred", "test", "test/21.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/21.zip", Digest::Sha256("80bd0348c003e12ced9d87736c1a4464d6a1446c2d70a04d7ae6a4d7f810a419"), HF_FRED),
    url("fred", "test", "test/29.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/29.zip", Digest::Sha256("095b2bfc9f386a3d0153b9605b84d1b44103aa8484c3bbad943e79f4053ec549"), HF_FRED),
    url("fred", "test", "test/34.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/34.zip", Digest::Sha256("994dc3230d51978450ddee537de27f53e0d0209569117d979bb348b3d61c96ac"), HF_FRED),
    url("fred", "test", "test/39.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/39.zip", Digest::Sha256("eff9f2f0713549f1276bc39bee4d5afcda06270aadb3c868feb625737056db37"), HF_FRED),
    url("fred", "test", "test/41.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/41.zip", Digest::Sha256("c323e1fa460e0285f5960efc4349c91ab04bc19f885a2287bd058c2389594b28"), HF_FRED),
    url("fred", "test", "test/46.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/46.zip", Digest::Sha256("5d1ae846cf678b6bcebb7743f8523326b557a6cd14d3d02bf7886888f753d462"), HF_FRED),
    url("fred", "test", "test/51.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/51.zip", Digest::Sha256("929f2c0c34fa6299bd132aa159361ffa0af1eb68558a14501a58d3fe1f73413f"), HF_FRED),
    url("fred", "test", "test/60.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/60.zip", Digest::Sha256("9cf1e94e419267ad856696fababc6126c75979a92c900c0ece8116285368899f"), HF_FRED),
    url("fred", "test", "test/63.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/63.zip", Digest::Sha256("f95259f3a183c7a23701c11d6b693c5a7e49853655a25985cee9d2b9b4be205d"), HF_FRED),
    url("fred", "test", "test/64.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/64.zip", Digest::Sha256("561366e8f143effed4cd02c817054c53ea9e420bb8eaa6a9dadb005b9b609b87"), HF_FRED),
    url("fred", "test", "test/65.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/65.zip", Digest::Sha256("cb468f1cea279da52ee65522d38268f0a9e96651867d2cf4730691a19a1bbbba"), HF_FRED),
    url("fred", "test", "test/80.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/80.zip", Digest::Sha256("3b0b2bf296cfb963a032c912a26768fe97d0f4164870a82a97444680f5a7974e"), HF_FRED),
    url("fred", "test", "test/83.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/83.zip", Digest::Sha256("ce9c7e0f6460f14d898814e739573705ce1cb588023e78a7a6abd1a218ee2631"), HF_FRED),
    url("fred", "test", "test/90.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/90.zip", Digest::Sha256("1c05e774cdecc46f9a2b1e6f37186227096f2524568f9ab991ee9b09a20a292a"), HF_FRED),
    url("fred", "test", "test/93.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/93.zip", Digest::Sha256("df8156a49f25868a77af64f8c7edeefc5f5c5e37e0b928c1f4b762d3d9507313"), HF_FRED),
    url("fred", "test", "test/110.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/110.zip", Digest::Sha256("0af090e881dda2d36765dece668eca2d001c477db35d03c482322c09f973e3fd"), HF_FRED),
    url("fred", "test", "test/111.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/111.zip", Digest::Sha256("2fc4ecdadc8a4c9a207042e066a839ce3468f2c7d76cba95a49a8c53c311a132"), HF_FRED),
    url("fred", "test", "test/114.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/114.zip", Digest::Sha256("3cd288206da318d0e0ad94455195cef8f453a8b818ea1cee4fddcf5bc1f9d952"), HF_FRED),
    url("fred", "test", "test/115.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/115.zip", Digest::Sha256("dc8e50dcb122b0b3c0910c239c8f1f165fc8ad33010a2f2ff4f3168cbf146a24"), HF_FRED),
    url("fred", "test", "test/127.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/127.zip", Digest::Sha256("e50105de92b081186a82d651186443dd29e28659554ac94a5089a4f8a78f3b8d"), HF_FRED),
    url("fred", "test", "test/128.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/128.zip", Digest::Sha256("68d613247d235034d2217f43cd2eeff4e4a985c440525b124c1eac3d1df94519"), HF_FRED),
    url("fred", "test", "test/129.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/129.zip", Digest::Sha256("52ebfafae7cd9dbb708447226dd2ddef1c62e3f936b72e765b14195295ccae35"), HF_FRED),
    url("fred", "test", "test/138.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/138.zip", Digest::Sha256("2e94136d9cbb7d2649eb79d6d896fd0a23a5a7d47e6e86ac0017becfea989af7"), HF_FRED),
    url("fred", "test", "test/139.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/139.zip", Digest::Sha256("17210d8cfb01d4323bc35d79d7231ba5fff4aa4bc065d76aae751c5745ea6be7"), HF_FRED),
    url("fred", "test", "test/142.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/142.zip", Digest::Sha256("e4df7cc608c2dc06202c915698338160abc3ddd61f8d1f99c5048eee874e70b3"), HF_FRED),
    url("fred", "test", "test/152.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/152.zip", Digest::Sha256("9ce28630fc2390f701ef4ef385a312418ce517afdff86c86553e61c61e0de79e"), HF_FRED),
    url("fred", "test", "test/153.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/153.zip", Digest::Sha256("647e5fb816bd765710d3b4cebb30a4ea89344e44e060079ea958d4bfd3f41c8e"), HF_FRED),
    url("fred", "test", "test/154.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/154.zip", Digest::Sha256("7c5e18fd70dd3e717b4ab9de2469380fa64027f1f3afe7573d640ee7449f570d"), HF_FRED),
    url("fred", "test", "test/162.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/162.zip", Digest::Sha256("da7e306130e70023e771b90f1089351affbd6e1f0d29885fd900a4b7a12601c0"), HF_FRED),
    url("fred", "test", "test/163.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/163.zip", Digest::Sha256("b376f1b8ac48e79cea82bfdc29e355d81b4d77edadbfea2cdc4caf673de4ce9e"), HF_FRED),
    url("fred", "test", "test/167.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/167.zip", Digest::Sha256("52df84c45512c5ae87b2e1d8a8f39af6fb0d859a57d946e5c492f446fb3f1627"), HF_FRED),
    url("fred", "test", "test/178.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/178.zip", Digest::Sha256("8a319881ae4fe7026ca353fe1a845f25329ce90d2a27bb7cdfae95fd5e51c3f6"), HF_FRED),
    url("fred", "test", "test/179.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/179.zip", Digest::Sha256("21035aba74c3bf1054ba6d222e21035ca198ab28885518472d9c022099eab67b"), HF_FRED),
    url("fred", "test", "test/187.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/187.zip", Digest::Sha256("f4c40a452208716357724a50aa8728c6cca5057946478566c31701d5ca319322"), HF_FRED),
    url("fred", "test", "test/194.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/194.zip", Digest::Sha256("becd8eaad95874e3941f6ece7cacd7c9087fe78819abd43c762af5c963a6f3fe"), HF_FRED),
    url("fred", "test", "test/195.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/195.zip", Digest::Sha256("2b792e451fc4daff254775bf3c32b3cf9d9c86e8202aae2038073847c6c891a1"), HF_FRED),
    url("fred", "test", "test/196.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/196.zip", Digest::Sha256("859d039206847dbc66372d9538b5292c7dc31c92790fa42329c96bd064ee4f51"), HF_FRED),
    url("fred", "test", "test/202.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/202.zip", Digest::Sha256("b9eafbd2b52b5f5f1ba7bf1b189652eb4558dde9553ab77dbf4e35347ede60cd"), HF_FRED),
    url("fred", "test", "test/210.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/210.zip", Digest::Sha256("65f60a435e9058425bff66d409b00eff7d34933c53c412351c754c4049815441"), HF_FRED),
    url("fred", "test", "test/217.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/217.zip", Digest::Sha256("bf07bfbebc3f2f60ce62339d906044db71ff456080cf6f6db60eb5079532c4e0"), HF_FRED),
    url("fred", "test", "test/219.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/219.zip", Digest::Sha256("7ec9a4f0d5e40caa43270ac507cd110635ef7e0bd38c5cab461f98b1f6c50547"), HF_FRED),
    url("fred", "test", "test/223.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/223.zip", Digest::Sha256("aaa6eda0edeedbc92ac02734b0dbf46a2cf28ad31771f7a55c947d764bc6c9e5"), HF_FRED),
    url("fred", "test", "test/230.zip", "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/test/230.zip", Digest::Sha256("6a2a02764f6a17c4df42e4891bb968b451ce65dab636e0342f6e3441795c01b9"), HF_FRED),
    url("dsec", "thun_00_a", "thun_00_a_events_left.zip", "https://download.ifi.uzh.ch/rpg/DSEC/train/thun_00_a/thun_00_a_events_left.zip", Digest::Sha256("63ed84769edb576cad8e99d9ba5234a597b00eaa8513ccc82f253c1de56780f0"), PIN),
    url("dsec", "thun_00_a_disparity", "thun_00_a_disparity_event.zip", "https://download.ifi.uzh.ch/rpg/DSEC/train/thun_00_a/thun_00_a_disparity_event.zip", Digest::Sha256("87e7f544c66a8df4566ca5421b84f7db4c9cb8ec3412baf570f6055e915df2af"), DSEC_GT),
    url("dsec", "thun_00_a_disparity_timestamps", "thun_00_a_disparity_timestamps.txt", "https://download.ifi.uzh.ch/rpg/DSEC/train/thun_00_a/thun_00_a_disparity_timestamps.txt", Digest::Sha256("eb81b0abae72688860e8db078abeed59d93def12876959d11ffeb2ede2b23354"), DSEC_GT),
    url("dsec", "thun_01_a", "thun_01_a_events_left.zip", "https://download.ifi.uzh.ch/rpg/DSEC/test/thun_01_a/thun_01_a_events_left.zip", Digest::Sha256("87a1d817e9c1a67c6795174a07dada0a2a4c629b6e60169304409dbbd17fa1d8"), PIN),
    url("m3ed", "car_urban_night_penno_small_loop_darker", "car_urban_night_penno_small_loop_darker_data.h5", "https://m3ed-dist.s3.us-west-2.amazonaws.com/processed/car_urban_night_penno_small_loop_darker/car_urban_night_penno_small_loop_darker_data.h5", Digest::Sha256("6341c2a99939b593e63f2c568e1f97fca8b938ba5bc85d67424aa100936b387b"), PIN),
    url("m3ed", "car_urban_night_penno_small_loop_darker_pose_gt", "car_urban_night_penno_small_loop_darker_pose_gt.h5", "https://m3ed-dist.s3.us-west-2.amazonaws.com/processed/car_urban_night_penno_small_loop_darker/car_urban_night_penno_small_loop_darker_pose_gt.h5", Digest::Md5("7871343310bc60ae12a526a29a0ceed3"), S3_ETAG_M3ED),
    url("ev-imo", "eval_box_npz", "eval_box_npz.tar.gz", "https://obj.umiacs.umd.edu/evimo1npz/eval_box_npz.tar.gz", Digest::Sha256("3dc282a776611317a29d9255332c17afe49ed8cdf0792e8d59d4c44bfc6a11f1"), PIN),
    manual("etram", "annotations", "Static/Eight class annotations/eight_class_annotations_test.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("8112b03be41dccf7e7636adb74be24425a8030a9146374e658ff69059d5ce2fa")), ETRAM),
    manual("etram", "annotations", "Static/Eight class annotations/eight_class_annotations_train.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("17fefab261b3b0ad415c1738d6129a42ed9f7ed786b57b06e7fc42e6486d8e81")), ETRAM),
    manual("etram", "annotations", "Static/Eight class annotations/eight_class_annotations_val.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("03ef6e7aad24bd7b7590d7b3e4efa9022d24b5c0188ee9da0383ae9f7dd5dbaa")), ETRAM),
    manual("etram", "ego", "Ego/ego_0.raw", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("641ded3e5d11de9e084af17a0400609920b63c326b51da62f47405b6e22cc5cc")), ETRAM),
    manual("etram", "ego", "Ego/ego_1.raw", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("5a1c955b1b0ea8c452011fa68a0f51ca592c8f7ab58c4fa3495a66c0bf804ca7")), ETRAM),
    manual("etram", "ego", "Ego/ego_2.raw", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("e5003c8d3aa1af810228e256930dd98f1cb4397221cb712fb2e3dc67176d7a49")), ETRAM),
    manual("etram", "ego", "Ego/ego_3.raw", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("2272470546095dc5f80384abd3625416ed41772237864df343b4f8e4724f57a1")), ETRAM),
    manual("etram", "ego", "Ego/ego_4.raw", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("3cc952995a7f9a48bd2f17426e6f05e9bff6ebddc36e2d74b814793d7eaaec50")), ETRAM),
    manual("etram", "ego", "Ego/ego_5.raw", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("9afb1d95acbc6ade46ea661fc8c1cc9844beb8f59f47faae28b0ca31a6d9187b")), ETRAM),
    manual("etram", "ego", "Ego/ego_6.raw", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("ccfc7f2354affd4f974ad752df95fdd170eb08319b29e0937bddcb0d98e161fc")), ETRAM),
    manual("etram", "ego", "Ego/ego_7.raw", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("c19ca95c56817a3c132303f6f97906ffe47699ab7acb3f534cd2ae88a8651edf")), ETRAM),
    manual("etram", "hdf5-test", "Static/HDF5/test_h5_1.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("1b277dbbd7e4b53274f683529e76943316318cbfe94f5d504440b3b9bf27641f")), ETRAM),
    manual("etram", "hdf5-test", "Static/HDF5/test_h5_2.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("4eebf690819b93114834bb17cc44649a2a35a134a9311a8d0c27f0688c7e53f0")), ETRAM),
    manual("etram", "hdf5-train", "Static/HDF5/train_h5_1.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("f9c95d71b48fbeae286ac1b9ed8a64e4f2d4d74db0605ec6952b8df310c58c77")), ETRAM),
    manual("etram", "hdf5-train", "Static/HDF5/train_h5_2.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("985aba85e82e9df121c1da2eeb52b8cfc7d8392d0aac7b6e24ea55ad81bd6edd")), ETRAM),
    manual("etram", "hdf5-train", "Static/HDF5/train_h5_3.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("ca9522524fd677f63e81bd31a6f2cdf04e3a54f83678700f0853cb67fba5f21e")), ETRAM),
    manual("etram", "hdf5-train", "Static/HDF5/train_h5_4.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("56ef2fe537cc887acecb156b934a2bbfed4e844acbacbcc3d390e1a97833dffa")), ETRAM),
    manual("etram", "hdf5-train", "Static/HDF5/train_h5_5.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("156e5467eb85bc56afce849c481dbc16b68ac63bcd18e73ac221a2a474b09cd7")), ETRAM),
    manual("etram", "hdf5-train", "Static/HDF5/train_h5_6.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("71aa20eabcf192d1918c27fb88cd44e9e3c8a34ad67e061cfed44aad3b157587")), ETRAM),
    manual("etram", "hdf5-val", "Static/HDF5/val_h5_1.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("e6d67c66ce2ea3658ad5fd7ce13c96713ff02da2e5b161d848c7c14400ce413b")), ETRAM),
    manual("etram", "hdf5-val", "Static/HDF5/val_h5_2.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("cfcd0b51d62cbd56c766af21e965343997b9b5bf1b2892b799290d1bf8e9f320")), ETRAM),
    manual("etram", "raw-test", "Static/Raw/test_1.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("5f8f2761fe33cef3970d620388541e42fd3f4ffa30bc386fa61e1db14ff8bac2")), ETRAM),
    manual("etram", "raw-test", "Static/Raw/test_2.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("658647d29918175bb6bfcd388a0018e8d678e7fabf3715621b3a8dd9d39d0774")), ETRAM),
    manual("etram", "raw-train", "Static/Raw/train1.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("c988fdfca424ea661cb421a0bf19dccc6b8ae70e39e0bb4e253119b362fe1771")), ETRAM),
    manual("etram", "raw-train", "Static/Raw/train2.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("6c4be28d83e064385596604cb4e224af3b43e41ccb46b487c8afa67eb3996901")), ETRAM),
    manual("etram", "raw-train", "Static/Raw/train3.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("a2ee83f4c851e9686bc11bc0cfffd50b7ffd61557425147d280d9db53f64562c")), ETRAM),
    manual("etram", "raw-train", "Static/Raw/train4.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("83beb4927fc6a9dde30e9514adf0090a4dff7d1c7fa395bbbb553a1c96fa1a4f")), ETRAM),
    manual("etram", "raw-train", "Static/Raw/train5.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("124915f2bfffa3c194f5437dc654087553bf8b6e71d14384553ed810752cdb65")), ETRAM),
    manual("etram", "raw-train", "Static/Raw/train6.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("5b2c448df1d9b0086a646fae00ec993afd195d3936de6e80bc8c2987f69e8673")), ETRAM),
    manual("etram", "raw-val", "Static/Raw/val_1.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("98a0d6108261f72da88a4d66f0c9786e8ea3e128f949997b04f0379f37e84c55")), ETRAM),
    manual("etram", "raw-val", "Static/Raw/val_2.zip", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("84fa54b543fbe3f7d3593b9db2d6d8dba9db3ec02a5ff9b84d3949b0499ae8a2")), ETRAM),
    manual("etram", "readme", "README.pdf", "https://docs.google.com/forms/d/e/1FAIpQLSfH2LI5oqWWfose-pBC3dsbaAMvRQuv0BI93njV_5wQjYx83w/viewform", Some(Digest::Sha256("b218ae6c48de3e0d174f5871d989ea67acf5b4e14f6910cb9a519bc4661f62cc")), ETRAM),
    url("n-cars", "all", "Prophesee_Dataset_n_cars.7z", "https://kdrive.infomaniak.com/2/app/975517/share/eb418265-0d5a-43a7-b87e-b3d785f17292/files/148/download", Digest::Sha256("f0ffff50eedc0ffc01e20a5fb4d7ec0bd5cd5b686df9b9c2864b8c5066f26a2e"), KDRIVE_N_CARS),
    manual("gen1", "train", "train", "https://www.prophesee.ai/2020/01/24/prophesee-gen1-automotive-detection-dataset/", None, NO_CHECKSUM_GEN1),
    manual("gen1", "val", "val", "https://www.prophesee.ai/2020/01/24/prophesee-gen1-automotive-detection-dataset/", None, NO_CHECKSUM_GEN1),
    manual("gen1", "test", "test", "https://www.prophesee.ai/2020/01/24/prophesee-gen1-automotive-detection-dataset/", None, NO_CHECKSUM_GEN1),
    manual("1mpx", "train", "train", "https://www.prophesee.ai/2020/11/24/automotive-megapixel-event-based-dataset/", None, NO_CHECKSUM_1MPX),
    manual("1mpx", "val", "val", "https://www.prophesee.ai/2020/11/24/automotive-megapixel-event-based-dataset/", None, NO_CHECKSUM_1MPX),
    manual("1mpx", "test", "test", "https://www.prophesee.ai/2020/11/24/automotive-megapixel-event-based-dataset/", None, NO_CHECKSUM_1MPX),
    url("1mpx", "mini-val", "moorea_2019-01-30_000_td_549500000_609500000_td.dat", "https://kdrive.infomaniak.com/2/app/975517/share/721f9913-a2de-44d4-8690-f7781ca84edb/files/12952/download", Digest::Sha256("9f62e0ab2ae43871eda67b1be6a53da291dcf1354275bfbc36cf682eea343ec7"), KDRIVE_1MPX_MINI),
    url("1mpx", "mini-val", "moorea_2019-01-30_000_td_549500000_609500000_bbox.npy", "https://kdrive.infomaniak.com/2/app/975517/share/721f9913-a2de-44d4-8690-f7781ca84edb/files/12944/download", Digest::Sha256("976b5db0f731dfb5690301482da85bb88fdd400a264a0cab8ad5883f02c0fd7e"), KDRIVE_1MPX_MINI),
    url("tum-vie", "mocap-6dof", "mocap-6dof-events_right.h5", "https://tumevent-vi.vision.in.tum.de/mocap-6dof/mocap-6dof-events_right.h5", Digest::Sha256("52a65168e28f4d086f68fd967270e3b48210379d3058113e53d89788e9fe9668"), PIN_OK),
    url("tum-vie", "mocap-6dof_gt", "mocap-6dof-vi_gt_data.tar.gz", "https://tumevent-vi.vision.in.tum.de/mocap-6dof/mocap-6dof-vi_gt_data.tar.gz", Digest::Sha256("3d5bc3ad0728fe8c46fc8fe778bdbb224867fbea84fdd272234ad9a3edf4eea5"), TUM_VIE_GT),
    url("ddd17", "rec1500314184", "rec1500314184.hdf5.7z", "https://drive.usercontent.google.com/download?id=1QjtT_UglQg0yGfbCNkSMV0XEPgWV7WIk&export=download&confirm=t", Digest::Sha256("db6cc5f389d8ec92d92c125f6c078c3ee9269814f009cbfe48a2abd90ded52fa"), PIN_OK),
    manual("ddd20", "all", "ddd20", "https://www.research-collection.ethz.ch/handle/20.500.11850/707895", None, NO_CHECKSUM_DDD20),
    url("ddd20", "rec1500314184", "rec1500314184.hdf5.7z", "https://drive.usercontent.google.com/download?id=1QjtT_UglQg0yGfbCNkSMV0XEPgWV7WIk&export=download&confirm=t", Digest::Sha256("db6cc5f389d8ec92d92c125f6c078c3ee9269814f009cbfe48a2abd90ded52fa"), DRIVE_DDD20),
    url("asl-dvs", "subject1", "g.aedat", "https://drive.usercontent.google.com/download?id=13UorKwqVyqYmBxnewTrIniia9U6cjKOX&export=download&confirm=t", Digest::Sha256("9b94e72617e1b8b2e1bfb20e55285da390944abc054bf6cd5503dd0fbaf193e8"), PIN_OK),
    url("dvs-lip", "all", "DVS-Lip.zip", "https://drive.usercontent.google.com/download?id=1dBEgtmctTTWJlWnuWxFtk8gfOdVVpkQ0&export=download&confirm=t", Digest::Md5("2dcb959255122d4cdeb6094ca282494b"), TONIC_DVSLIP),
    url("3et", "all", "ThreeET_Eyetracking.zip", "https://dl.dropboxusercontent.com/s/1hyer8egd8843t9/ThreeET_Eyetracking.zip?dl=0", Digest::Md5("b6c652b06fdfd85721f39e2dbe12f4e8"), TONIC_3ET),
    url("vpr", "sunset1", "20200421_170039-sunset1_concat.mp4", "https://zenodo.org/api/records/4302805/files/20200421_170039-sunset1_concat.mp4/content", Digest::Md5("92c91146c317afcaf711200ec4724905"), ZENODO_VPR),
    url("vpr", "sunset1", "20200421_170039-sunset1_concat.nmea", "https://zenodo.org/api/records/4302805/files/20200421_170039-sunset1_concat.nmea/content", Digest::Md5("11f0107a4df845fd315e9134fbee5c1e"), ZENODO_VPR),
    url("vpr", "sunset1", "dvs_vpr_2020-04-21-17-03-03.bag", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-21-17-03-03.bag/content", Digest::Md5("04473f623aec6bda3d7eadfecfc1b2ce"), ZENODO_VPR),
    url("vpr", "sunset1", "dvs_vpr_2020-04-21-17-03-03_hot_pixels.txt", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-21-17-03-03_hot_pixels.txt/content", Digest::Md5("b1b37527a8275964ba37a9dcec9a1f11"), ZENODO_VPR),
    url("vpr", "sunset2", "20200422_172431-sunset2_concat.mp4", "https://zenodo.org/api/records/4302805/files/20200422_172431-sunset2_concat.mp4/content", Digest::Md5("419bd2c50aa5696c0a84db4374d8aa73"), ZENODO_VPR),
    url("vpr", "sunset2", "20200422_172431-sunset2_concat.nmea", "https://zenodo.org/api/records/4302805/files/20200422_172431-sunset2_concat.nmea/content", Digest::Md5("ff879bf22a9552a6d8500a98cff6c7f9"), ZENODO_VPR),
    url("vpr", "sunset2", "dvs_vpr_2020-04-22-17-24-21.bag", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-22-17-24-21.bag/content", Digest::Md5("ca6db080a4054196fe65825bce3db351"), ZENODO_VPR),
    url("vpr", "sunset2", "dvs_vpr_2020-04-22-17-24-21_hot_pixels.txt", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-22-17-24-21_hot_pixels.txt/content", Digest::Md5("2ddf8a73c90afcde02bb7a48409e5a3e"), ZENODO_VPR),
    url("vpr", "daytime", "20200424_151015-daytime_concat.mp4", "https://zenodo.org/api/records/4302805/files/20200424_151015-daytime_concat.mp4/content", Digest::Md5("7aa23137ba75b4fcdf5a4be5d1bd960b"), ZENODO_VPR),
    url("vpr", "daytime", "20200424_151015-daytime_concat.nmea", "https://zenodo.org/api/records/4302805/files/20200424_151015-daytime_concat.nmea/content", Digest::Md5("867fdf43ef393ac7e8de251c1a5cd585"), ZENODO_VPR),
    url("vpr", "daytime", "dvs_vpr_2020-04-24-15-12-03.bag", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-24-15-12-03.bag/content", Digest::Md5("909569732e323ff04c94379a787f2a69"), ZENODO_VPR),
    url("vpr", "daytime", "dvs_vpr_2020-04-24-15-12-03_hot_pixels.txt", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-24-15-12-03_hot_pixels.txt/content", Digest::Md5("00e00b0166c84dd15a4fc3186d8c623b"), ZENODO_VPR),
    url("vpr", "night", "20200427_181204-night_concat.mp4", "https://zenodo.org/api/records/4302805/files/20200427_181204-night_concat.mp4/content", Digest::Md5("a0e87f8206caed2889585e255b7c41c2"), ZENODO_VPR_OK),
    url("vpr", "night", "20200427_181204-night_concat.nmea", "https://zenodo.org/api/records/4302805/files/20200427_181204-night_concat.nmea/content", Digest::Md5("441e6673e0dfc8746f76cd646c4aba8d"), ZENODO_VPR_OK),
    url("vpr", "night", "dvs_vpr_2020-04-27-18-13-29.bag", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-27-18-13-29.bag/content", Digest::Md5("e80b6c0434690908d855445792d4de3b"), ZENODO_VPR_OK),
    url("vpr", "night", "dvs_vpr_2020-04-27-18-13-29_hot_pixels.txt", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-27-18-13-29_hot_pixels.txt/content", Digest::Md5("e7660b90e9628cce6213a23916af96e5"), ZENODO_VPR_OK),
    url("vpr", "morning", "20200428_091154-morning_concat.mp4", "https://zenodo.org/api/records/4302805/files/20200428_091154-morning_concat.mp4/content", Digest::Md5("77a88e84a4872bda02381b641848bbdf"), ZENODO_VPR),
    url("vpr", "morning", "20200428_091154-morning_concat.nmea", "https://zenodo.org/api/records/4302805/files/20200428_091154-morning_concat.nmea/content", Digest::Md5("b86af464ceac478711e52ef4271c198c"), ZENODO_VPR),
    url("vpr", "morning", "dvs_vpr_2020-04-28-09-14-11.bag", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-28-09-14-11.bag/content", Digest::Md5("7854ede61c0947adb0f072a041dc3bad"), ZENODO_VPR),
    url("vpr", "morning", "dvs_vpr_2020-04-28-09-14-11_hot_pixels.txt", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-28-09-14-11_hot_pixels.txt/content", Digest::Md5("af893eb324b7f672f3c5dd2933ac5894"), ZENODO_VPR),
    url("vpr", "sunrise", "20200429_061912-sunrise_concat.mp4", "https://zenodo.org/api/records/4302805/files/20200429_061912-sunrise_concat.mp4/content", Digest::Md5("5e9edd6c3f177a9bdbe7b9c7b8b6b6c4"), ZENODO_VPR),
    url("vpr", "sunrise", "20200429_061912-sunrise_concat.nmea", "https://zenodo.org/api/records/4302805/files/20200429_061912-sunrise_concat.nmea/content", Digest::Md5("ec04cf35c10eb5b519b11297adef024b"), ZENODO_VPR),
    url("vpr", "sunrise", "dvs_vpr_2020-04-29-06-20-23.bag", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-29-06-20-23.bag/content", Digest::Md5("d7ccfeb6539f1e7b077ab4fe6f45193c"), ZENODO_VPR),
    url("vpr", "sunrise", "dvs_vpr_2020-04-29-06-20-23_hot_pixels.txt", "https://zenodo.org/api/records/4302805/files/dvs_vpr_2020-04-29-06-20-23_hot_pixels.txt/content", Digest::Md5("f95ce15f47ae22fae999d229d9d073c7"), ZENODO_VPR),
    url("ebbinnot", "events", "EBBINNOT.zip", "https://zenodo.org/api/records/4574759/files/EBBINNOT.zip/content", Digest::Md5("f8d44c4a66f17dd68bdbb89a24fbca48"), ZENODO_EBBINNOT),
    url("ebbinnot", "aedat4", "EBBINNOT_AEDAT4.zip", "https://zenodo.org/api/records/4574759/files/EBBINNOT_AEDAT4.zip/content", Digest::Md5("46bb1f16275577859e0333602dce9c38"), ZENODO_EBBINNOT_OK),
    url("ebbinnot", "scripts", "Readme.md", "https://zenodo.org/api/records/4574759/files/Readme.md/content", Digest::Md5("4ea6ad74b79fe17d14f08707bc8b3da7"), ZENODO_EBBINNOT),
    url("ebbinnot", "scripts", "make_dataset_images_RGB_full.m", "https://zenodo.org/api/records/4574759/files/make_dataset_images_RGB_full.m/content", Digest::Md5("b410f84839de32f1e0ec995d58ce93b1"), ZENODO_EBBINNOT),
    url("ebbinnot", "scripts", "make_dataset_images_full.m", "https://zenodo.org/api/records/4574759/files/make_dataset_images_full.m/content", Digest::Md5("473ac86c738c9f04c9afe0de88ebea2a"), ZENODO_EBBINNOT),
    url("poker-dvs", "test", "pips_test.tar.gz", "https://raw.githubusercontent.com/neuromorphs/tonic/d1f1ced331ad10093f8d496eded643b76044d7cb/tonic/datasets/pips_test.tar.gz", Digest::Md5("eef2bf7d0d3defae89a6fa98b07c17af"), TONIC_POKER),
    url("raw2event", "10000_automobile_5_1087", "10000_automobile_5_1087_20251224_105416.aedat4", "https://huggingface.co/datasets/raw2event/raw2event/resolve/5e6960ef9b9baf8868ba33fe430210275b791f89/events_aedat4/10000_automobile_5_1087_20251224_105416.aedat4", Digest::Sha256("b9ecb54b335d84039ed38b0aaafa070c6f4a9ec05f20091ce104a07144b8bb0d"), HF_RAW2EVENT),
    url("thu-eact-50-chl", "all", "THU-EACT-50-CHL.zip", "https://drive.usercontent.google.com/download?id=1a5r6cw0nVX0Xe-ZzVLAhEwa9oMm4MUbS&export=download&confirm=t", Digest::Sha256("abcfe33aaeebd6040e8f4ec8dc28f78237fcce2ba413c4297b1aead1d35da6f2"), PIN_1103),
    url("seact", "all", "seact.bin", "https://drive.usercontent.google.com/download?id=1AO8KGzFT6784kiW2OzAgi0a-jqmzl-x6&export=download&confirm=t", Digest::Sha256("c1f3736b831fc5236265f45650e571cdd758a83be02e77e57050b500c25765c0"), PIN_1103),
    url("seact", "lists", "lists/SeAct_train.txt", "https://raw.githubusercontent.com/jiazhou-garland/ExACT/d40c6b2ac3bd344f65548b056d2600456fe79bc0/Dataloader/SeAct/SeAct_train.txt", Digest::Sha256("0ca9d66c97c42a06795c9bf9d7ab3737f404d03d48272e4dd5ac31af79a281f1"), EXACT_LISTS),
    url("seact", "lists", "lists/SeAct_val.txt", "https://raw.githubusercontent.com/jiazhou-garland/ExACT/d40c6b2ac3bd344f65548b056d2600456fe79bc0/Dataloader/SeAct/SeAct_val.txt", Digest::Sha256("fa245c996314cdf663a11ef7a0fa1126e3152296f4cfbe932d19ae0c79124ca1"), EXACT_LISTS),
    url("dsec-det", "labels", "dsec-det_left_object_detections.zip", "https://download.ifi.uzh.ch/rpg/DSEC/detection/dsec-det_left_object_detections.zip", Digest::Sha256("a5840ac612b169a4942fba1437c05ce4c48b9aedde06c7fb56744573ff49eb1f"), PIN_1103),
    url("dsec-det", "zurich_city_00_a", "zurich_city_00_a_events_left.zip", "https://download.ifi.uzh.ch/rpg/DSEC/train/zurich_city_00_a/zurich_city_00_a_events_left.zip", Digest::Sha256("2777e293d7377386e1149a2cb0beaa11e3b6907a70748e8d6ee7e04e813a4f42"), PIN_1103),
    url("ebssa", "all", "labelled_ebssa.h5", "https://drive.usercontent.google.com/download?id=1lCh2HWvxEzzaBHT5TlPuyUn6XPM5OVWN&export=download&confirm=t", Digest::Sha256("50a540354af30fdaf208970e9b50bc05b2b301d4491764bb7eeb20d685532cb0"), PIN_1103),
    url("uzh-fpv", "indoor_forward_3", "indoor_forward_3_davis_with_gt.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv-newer-versions/v3/indoor_forward_3_davis_with_gt.bag", Digest::Sha256("8054f78524da6def4e87318e6386406cc4c6c5e89bd60afdc3c7a91f4ce35807"), PIN_1103),
    url("uzh-fpv", "indoor_45_2", "indoor_45_2_davis_with_gt.bag", "https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv-newer-versions/v3/indoor_45_2_davis_with_gt.bag", Digest::Sha256("ed892ff9bac4beaa3729797cf8aaad1745336cc61b4904210352317513f9b42a"), PIN_1103),
    url("ced", "all", "CED_simple.zip", "https://download.ifi.uzh.ch/rpg/web/datasets/CED/CED_simple.zip", Digest::Sha256("80221c640028b1cdb69ee2dfff0727af74d497f2628b704ff1b6e590e2218930"), PIN_1103),
    url("edat24", "all", "idle.zip", "https://zenodo.org/api/records/10688518/files/idle.zip/content", Digest::Md5("06d2f77a92341a6ebb49a3fe66310f9d"), ZENODO_EDAT24),
    url("edat24", "all", "pick.zip", "https://zenodo.org/api/records/10688518/files/pick.zip/content", Digest::Md5("c448b706c03b473c0965788ec27989fc"), ZENODO_EDAT24),
    url("edat24", "all", "place.zip", "https://zenodo.org/api/records/10688518/files/place.zip/content", Digest::Md5("145b4d69c87c425e58eed771d6f33f2c"), ZENODO_EDAT24),
    url("edat24", "all", "screw.zip", "https://zenodo.org/api/records/10688518/files/screw.zip/content", Digest::Md5("d91b08994f57fd072a91f35820f683d3"), ZENODO_EDAT24),
    url("pedro", "info", "info.txt", "https://zenodo.org/api/records/13331985/files/info.txt/content", Digest::Md5("e497f12eea6a5afc3f569906dbd591e6"), ZENODO_PEDRO),
    url("pedro", "yolo", "yolo.zip", "https://zenodo.org/api/records/13331985/files/yolo.zip/content", Digest::Md5("d52445f6197d1b78482d8a64d0bdf0a9"), ZENODO_PEDRO),
    url("pedro", "numpy", "numpy.zip", "https://zenodo.org/api/records/13331985/files/numpy.zip/content", Digest::Md5("527c8e6da8d09d89674cd4580fca72b6"), ZENODO_PEDRO),
    url("seenic", "hubble-approach-fast-centre", "hubble-approach-fast-centre.tar.gz", "https://zenodo.org/api/records/7370076/files/hubble-approach-fast-centre.tar.gz/content", Digest::Md5("dab661fd48980923ab84bf4aa69f8c0f"), ZENODO_SEENIC),
    url("reach", "all", "dataset.zip", "https://zenodo.org/api/records/23019013/files/dataset.zip/content", Digest::Md5("de9de702289c1195d98a5bb2adcb30de"), ZENODO_REACH_OK),
    url("edht21", "dvs", "DVS_Data.zip", "https://zenodo.org/api/records/4918320/files/DVS_Data.zip/content", Digest::Md5("3640bcd595a9de347c29448a322648b2"), ZENODO_EDHT21),
    url("griffin-intrusion", "day2-camera2", "GRIFFIN-20200703-Day2-Davis346_camera-2.bag", "https://zenodo.org/api/records/3929689/files/GRIFFIN-20200703-Day2-Davis346_camera-2-v0-10.5281%3Azenodo.%203929689.bag/content", Digest::Md5("01a099732dc7db9644847fefdfdddaed"), ZENODO_GRIFFIN),
    url("uzh-fpv", "indoor_45_16_davis", "indoor_45_16_davis.bag", "https://rpg.ifi.uzh.ch/datasets/uzh-fpv-newer-versions/v3/indoor_45_16_davis.bag", Digest::Sha256("b7f8f98b6fcc971bda9407b9f34cff86fc7a60fbccfa910bb7c3a6b576496fe1"), PIN_OK),
    url("eccv18-stereo", "monitor1", "monitor1.bag", "https://rpg.ifi.uzh.ch/datasets/eccv18_stereo_davis/bags/monitor1.bag", Digest::Sha256("51154c9f51d6ac9042fd77396f808be86c9a53ff4b5739c6becc82d156a33d36"), PIN_OK),
    url("ced", "additional_ir_filter", "CED_additional_IR_filter.zip", "https://rpg.ifi.uzh.ch/datasets/CED/CED_additional_IR_filter.zip", Digest::Sha256("a9942fc14e0c7b402fbffdeee2f506af98a8f1edac3116281e4018ad169948ff"), PIN_OK),
    url("eds", "00_peanuts_dark", "00_peanuts_dark.tgz", "https://download.ifi.uzh.ch/rpg/eds/dataset/00_peanuts_dark/00_peanuts_dark.tgz", Digest::Sha256("09b98d1098056663b429939e594a1ea857f349e63539a880ff345fc72b3eb7b5"), PIN_OK),
];

pub fn names() -> Vec<String> {
    names_in(REGISTRY)
}

fn names_in(table: &[Remote]) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    for r in table {
        let n = format!("{}/{}", r.dataset, r.split);
        if v.last() != Some(&n) {
            v.push(n);
        }
    }
    v
}

fn canonical(dataset: &str) -> String {
    let d = dataset.to_ascii_lowercase().replace('_', "-");
    if d == "nmnist" { "n-mnist".to_string() } else { d }
}

fn parts_in<'a>(table: &'a [Remote], dataset: &str, split: &str) -> Result<Vec<&'a Remote>, String> {
    let d = canonical(dataset);
    let found: Vec<&Remote> = table.iter().filter(|r| r.dataset == d && r.split == split).collect();
    if found.is_empty() {
        return Err(format!("no dataset '{dataset}' split '{split}'; the registry holds {}", names_in(table).join(", ")));
    }
    Ok(found)
}

fn lookup_in<'a>(table: &'a [Remote], dataset: &str, split: &str) -> Result<&'a Remote, String> {
    let found = parts_in(table, dataset, split)?;
    if found.len() > 1 {
        return Err(format!("{dataset}/{split} holds {} files; use fetch_all to get every one", found.len()));
    }
    Ok(found[0])
}

pub const READ_OPTIONS: &[(&str, Option<(u16, u16)>, Option<&str>, Option<&str>, Option<&str>, Option<&str>, &str)] = &[
    ("tum-vie", Some((1280, 720)), None, None, None, None, "TUM-VIE paper (Klenk et al., IROS 2021): Prophesee Gen4 sensors at 1280x720; the h5 files declare no geometry"),
    ("dvs-lip", Some((128, 128)), None, None, None, None, "tonic/datasets/dvs_lips.py sensor_size (128, 128, 2); the npy files declare no geometry"),
    ("poker-dvs", Some((35, 35)), Some("txyp"), None, None, None, "tonic/datasets/pokerdvs.py sensor_size (35, 35, 2) and dtype t,x,y,p for its Nx4 npy files"),
    ("3et", Some((240, 180)), Some("txyp"), None, None, None, "tonic/datasets/threeET_eyetracking.py sensor_size (240, 180, 2) and its events[:, 0..4] order t,x,y,p"),
    ("vpr", None, None, Some("ns"), None, None, "the VPR bags carry nanosecond ROS stamps: a microsecond read refused the night bag and timestamp_unit='ns' read all 372,078,651 events exactly against a rosbags parse on 2026-10-29"),
    ("seenic", Some((640, 480)), None, None, None, None, "meta.json in each SEENIC sequence gives frame width 640 and height 480; its events.csv declares no geometry"),
    ("griffin-intrusion", None, None, Some("ns"), None, None, "the GRIFFIN bags carry nanosecond ROS stamps: a microsecond read refused the day2-camera2 bag and timestamp_unit='ns' read all 114,113 events exactly against a rosbags parse on 2026-10-29"),
    ("uzh-fpv", None, None, Some("ns"), None, None, "the UZH-FPV DAVIS bags carry nanosecond ROS stamps; timestamp_unit='ns' read indoor_45_16_davis.bag exactly against a rosbags parse on 2026-10-29"),
    ("eccv18-stereo", None, None, Some("ns"), Some("/davis_left/events"), None, "the ECCV18 stereo DAVIS bags carry nanosecond ROS stamps and two event topics, /davis_left/events and /davis_right/events; timestamp_unit='ns' with stream='/davis_left/events' read all 3,262,947 left events of monitor1.bag exactly against a rosbags parse on 2026-10-29"),
    ("ced", None, None, Some("ns"), None, None, "the CED bags carry nanosecond ROS stamps; timestamp_unit='ns' read outdoor_shadow_density_infrared.bag exactly against a rosbags parse on 2026-10-29"),
    ("reach", None, None, None, None, Some("raw"), "the Reach authors' own surface images match the stored x and stored polarity bit of their AEDAT2 files on 209 of 209 images (7 classes, 100 ms windows), and the jAER rule that is the DVS128 default flips both; this keeps the stored values their labels follow"),
    ("1mpx", Some((1280, 720)), None, None, None, None, "1 Megapixel paper (Perot et al., NeurIPS 2020, arXiv 2009.13436): a Prophesee Gen4 sensor at 1280x720; the _td.h5 files declare no geometry"),
    ("eds", Some((640, 480)), None, None, None, None, "EDS paper (Hidalgo-Carrio et al., CVPR 2022): a Prophesee Gen3 event camera at 640x480; the events.h5 files declare no geometry"),
];

const DDD17_MD5: &str = "md5sums.txt published with the DDD17 recordings, value read 2026-10-29; matched the hdf5 extracted with py7zr from the pinned .7z on 2026-10-29";

pub const EXTRACTED: &[(&str, &str, &str, Digest, &str)] = &[
    ("ddd17", "rec1500314184", "rec1500314184.hdf5", Digest::Md5("a5533ffe4b2cd4eed94b50032da2d4c6"), DDD17_MD5),
];

fn verify_extracted(r: &Remote, dir: &Path) -> Result<(), String> {
    for (_, _, name, digest, source) in EXTRACTED.iter().filter(|e| e.0 == r.dataset && e.1 == r.split) {
        let p = dir.join(name);
        if p.is_file() {
            verify(&Remote { file_name: name, digest: Some(*digest), digest_source: source, ..*r }, &p)?;
        }
    }
    Ok(())
}

pub fn read_options(dataset: &str) -> (Option<(u16, u16)>, Option<&'static str>, Option<&'static str>, Option<&'static str>, Option<&'static str>) {
    READ_OPTIONS.iter().find(|o| o.0 == dataset).map_or((None, None, None, None, None), |o| (o.1, o.2, o.3, o.4, o.5))
}

fn fetch_in(table: &[Remote], dataset: &str, split: &str, root: &Path, download: bool) -> Result<Fetched, String> {
    fetch_remote(lookup_in(table, dataset, split)?, root, download)
}

fn fetch_all_in(table: &[Remote], dataset: &str, split: &str, root: &Path, download: bool) -> Result<Vec<Fetched>, String> {
    parts_in(table, dataset, split)?.into_iter().map(|r| fetch_remote(r, root, download)).collect()
}

pub fn parts(dataset: &str, split: &str) -> Result<Vec<&'static Remote>, String> {
    parts_in(REGISTRY, dataset, split)
}

pub fn lookup(dataset: &str, split: &str) -> Result<&'static Remote, String> {
    lookup_in(REGISTRY, dataset, split)
}

pub fn fetch(dataset: &str, split: &str, root: &Path, download: bool) -> Result<Fetched, String> {
    fetch_in(REGISTRY, dataset, split, root, download)
}

pub fn fetch_all(dataset: &str, split: &str, root: &Path, download: bool) -> Result<Vec<Fetched>, String> {
    fetch_all_in(REGISTRY, dataset, split, root, download)
}

pub fn fetch_remote(r: &Remote, root: &Path, download: bool) -> Result<Fetched, String> {
    let dir = root.join(r.dataset);
    let path = dir.join(r.file_name);
    if path.exists() {
        if path.is_dir() {
            return Ok(Fetched { path, sha256: String::new(), downloaded: false });
        }
        let sha256 = verify(r, &path)?;
        verify_extracted(r, &dir)?;
        return Ok(Fetched { path, sha256, downloaded: false });
    }
    let url = match r.source {
        Source::Manual(page) => {
            return Err(format!(
                "{}/{} cannot be downloaded automatically: its publisher serves it through the form at {page}; place the split at {}",
                r.dataset, r.split, path.display()
            ))
        }
        Source::Url(url) => url,
    };
    if !download {
        return Err(format!(
            "{}/{} is not at {}; pass download=True to fetch it from {url}",
            r.dataset, r.split, path.display()
        ));
    }
    let parent = path.parent().unwrap_or(&dir);
    std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let part = PathBuf::from(format!("{}.part", path.display()));
    let mut out = None;
    for _ in 0..4 {
        let o = Command::new("curl")
            .args(["-L", "--fail", "--silent", "--show-error", "--connect-timeout", "30", "--speed-limit", "10000", "--speed-time", "60", "-C", "-", "-o"])
            .arg(&part)
            .arg(url)
            .output()
            .map_err(|e| format!("download of {}/{} needs curl on PATH: {e}", r.dataset, r.split))?;
        let done = o.status.success();
        out = Some(o);
        if done {
            break;
        }
    }
    let out = out.unwrap();
    let page = out.status.success() && looks_like_html(&part);
    if page {
        let _ = std::fs::remove_file(&part);
    }
    if page || !out.status.success() {
        if let Err(e) = fetch_ranges(url, &part) {
            let kept = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            let tail = if kept > 0 { format!("; {kept} bytes kept at {}, and the next fetch resumes from them", part.display()) } else { String::new() };
            let first = if page { "returned a web page instead of the file".to_string() } else { format!("failed: {}", String::from_utf8_lossy(&out.stderr).trim()) };
            return Err(format!("download of {url} {first}; a ranged download also failed: {e}{tail}"));
        }
    }
    let sha256 = match verify(r, &part) {
        Ok(s) => s,
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            return Err(e);
        }
    };
    std::fs::rename(&part, &path).map_err(|e| format!("{}: {e}", path.display()))?;
    verify_extracted(r, &dir)?;
    Ok(Fetched { path, sha256, downloaded: true })
}

const RANGE_CHUNK: u64 = 64 << 20;
const RANGE_TRIES: u64 = 8;

fn looks_like_html(path: &Path) -> bool {
    let mut head = [0u8; 64];
    let n = File::open(path).and_then(|mut f| f.read(&mut head)).unwrap_or(0);
    let s = String::from_utf8_lossy(&head[..n]).trim_start().to_ascii_lowercase();
    s.starts_with("<!doctype html") || s.starts_with("<html")
}

fn content_range_total(headers: &str) -> Option<u64> {
    headers
        .lines()
        .filter_map(|l| l.trim().to_ascii_lowercase().strip_prefix("content-range:").map(str::to_string))
        .last()
        .and_then(|v| v.rsplit('/').next().and_then(|n| n.trim().parse().ok()))
}

fn fetch_ranges(url: &str, part: &Path) -> Result<(), String> {
    let chunk = PathBuf::from(format!("{}.range", part.display()));
    let curl = |range: &str, headers: bool| {
        let mut c = Command::new("curl");
        c.args(["-L", "--fail", "--silent", "--show-error", "--connect-timeout", "30", "--speed-limit", "10000", "--speed-time", "60", "-r", range]);
        if headers {
            c.args(["-D", "-"]);
        }
        c.arg("-o").arg(&chunk).arg(url).output().map_err(|e| format!("curl: {e}"))
    };
    let mut size = None;
    for i in 0..RANGE_TRIES {
        if i > 0 {
            std::thread::sleep(std::time::Duration::from_secs(5 * i));
        }
        size = content_range_total(&String::from_utf8_lossy(&curl("0-0", true)?.stdout));
        if size.is_some() {
            break;
        }
    }
    let _ = std::fs::remove_file(&chunk);
    let size = size.ok_or_else(|| "the server gave no Content-Range for bytes 0-0".to_string())?;
    let mut kept = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(part).map_err(|e| format!("{}: {e}", part.display()))?;
    while kept < size {
        let end = (kept + RANGE_CHUNK).min(size) - 1;
        let want = end - kept + 1;
        let mut got = false;
        for i in 0..RANGE_TRIES {
            if i > 0 {
                std::thread::sleep(std::time::Duration::from_secs(5 * i));
            }
            let o = curl(&format!("{kept}-{end}"), false)?;
            if o.status.success() && std::fs::metadata(&chunk).map(|m| m.len()).unwrap_or(0) == want {
                got = true;
                break;
            }
        }
        if !got {
            let _ = std::fs::remove_file(&chunk);
            return Err(format!("bytes {kept}-{end} of {size} did not arrive"));
        }
        let mut c = File::open(&chunk).map_err(|e| format!("{}: {e}", chunk.display()))?;
        io::copy(&mut c, &mut f).map_err(|e| format!("{}: {e}", part.display()))?;
        kept = end + 1;
    }
    let _ = std::fs::remove_file(&chunk);
    Ok(())
}

pub fn verify(r: &Remote, path: &Path) -> Result<String, String> {
    let (sha, md5) = digests(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (kind, want, got) = match r.digest {
        Some(Digest::Sha256(w)) => ("sha256", w, sha.as_str()),
        Some(Digest::Md5(w)) => ("md5", w, md5.as_str()),
        None => return Ok(sha),
    };
    if !want.eq_ignore_ascii_case(got) {
        return Err(format!(
            "{} has {kind} {got}, but {}/{} is {want} ({}); remove the file and fetch it again",
            path.display(), r.dataset, r.split, r.digest_source
        ));
    }
    Ok(sha)
}

pub fn digests(path: &Path) -> io::Result<(String, String)> {
    let mut f = File::open(path)?;
    let mut sha = Sha256::new();
    let mut md5 = Md5::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
        md5.update(&buf[..n]);
    }
    Ok((hex(&sha.finalize()), hex(&md5.finish())))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub struct Md5 {
    s: [u32; 4],
    buf: Vec<u8>,
    len: u64,
}

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

impl Default for Md5 {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5 {
    pub fn new() -> Self {
        Md5 { s: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476], buf: Vec::with_capacity(64), len: 0 }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        if !self.buf.is_empty() {
            let take = (64 - self.buf.len()).min(data.len());
            self.buf.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.buf.len() == 64 {
                let block: [u8; 64] = self.buf[..].try_into().unwrap();
                self.block(&block);
                self.buf.clear();
            }
        }
        let mut chunks = data.chunks_exact(64);
        for c in &mut chunks {
            self.block(c.try_into().unwrap());
        }
        self.buf.extend_from_slice(chunks.remainder());
    }

    pub fn finish(mut self) -> [u8; 16] {
        let bits = self.len.wrapping_mul(8);
        let mut pad = vec![0x80u8];
        pad.resize(((119 - (self.len % 64) as usize) % 64) + 1, 0);
        let len = self.len;
        self.update(&pad);
        self.update(&bits.to_le_bytes());
        self.len = len;
        let mut out = [0u8; 16];
        for (i, w) in self.s.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn block(&mut self, b: &[u8; 64]) {
        let m: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let [mut a, mut bb, mut c, mut d] = self.s;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((bb & c) | (!bb & d), i),
                1 => ((d & bb) | (!d & c), (5 * i + 1) % 16),
                2 => (bb ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (bb | !d), (7 * i) % 16),
            };
            let k = ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32;
            let t = d;
            d = c;
            c = bb;
            bb = bb.wrapping_add(a.wrapping_add(f).wrapping_add(k).wrapping_add(m[g]).rotate_left(MD5_S[i]));
            a = t;
        }
        self.s[0] = self.s[0].wrapping_add(a);
        self.s[1] = self.s[1].wrapping_add(bb);
        self.s[2] = self.s[2].wrapping_add(c);
        self.s[3] = self.s[3].wrapping_add(d);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn content_range_total_reads_the_size_after_redirects() {
        let h = "HTTP/1.1 302 Found\r\nLocation: x\r\n\r\nHTTP/2 206\r\nContent-Range: bytes 0-0/773104681\r\n";
        assert_eq!(content_range_total(h), Some(773104681));
        assert_eq!(content_range_total("HTTP/2 200\r\ncontent-type: text/html\r\n"), None);
    }

    use super::*;

    fn md5_hex(s: &[u8]) -> String {
        let mut m = Md5::new();
        m.update(s);
        hex(&m.finish())
    }

    #[test]
    fn md5_matches_the_rfc_1321_vectors() {
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(md5_hex(b"message digest"), "f96b697d7cb7938d525a2f31aaf161d0");
        assert_eq!(
            md5_hex(b"12345678901234567890123456789012345678901234567890123456789012345678901234567890"),
            "57edf4a22be3c955ac49da2e2107b67a"
        );
    }

    #[test]
    fn md5_is_the_same_in_any_chunking() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        let whole = md5_hex(&data);
        let mut m = Md5::new();
        for c in data.chunks(13) {
            m.update(c);
        }
        assert_eq!(hex(&m.finish()), whole);
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("event-vision-sdk-registry-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn file_url(p: &Path) -> &'static str {
        Box::leak(format!("file://{}", p.display()).into_boxed_str())
    }

    #[test]
    fn a_missing_split_is_fetched_only_with_download_and_checked_against_its_digest() {
        let d = scratch("dl");
        let src = d.join("served.bin");
        std::fs::write(&src, b"abc").unwrap();
        let root = d.join("root");
        let r = Remote { dataset: "toy", split: "test", file_name: "toy.bin", source: Source::Url(file_url(&src)), digest: Some(Digest::Md5("900150983cd24fb0d6963f7d28e17f72")), digest_source: "test" };
        let e = fetch_remote(&r, &root, false).unwrap_err();
        assert!(e.contains("download=True"), "{e}");
        assert!(!root.join("toy").exists());
        let f = fetch_remote(&r, &root, true).unwrap();
        assert!(f.downloaded);
        assert_eq!(f.sha256, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(std::fs::read(&f.path).unwrap(), b"abc");
        let again = fetch_remote(&r, &root, false).unwrap();
        assert!(!again.downloaded);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_ddd17_hdf5_extracted_beside_its_archive_is_checked_against_the_publisher_md5() {
        let d = scratch("ddd17");
        let src = d.join("served.bin");
        std::fs::write(&src, b"abc").unwrap();
        let root = d.join("root");
        let r = Remote { dataset: "ddd17", split: "rec1500314184", file_name: "rec1500314184.hdf5.7z", source: Source::Url(file_url(&src)), digest: Some(Digest::Md5("900150983cd24fb0d6963f7d28e17f72")), digest_source: "test" };
        assert!(fetch_remote(&r, &root, true).unwrap().downloaded);
        std::fs::write(root.join("ddd17/rec1500314184.hdf5"), b"not the recording").unwrap();
        let e = fetch_remote(&r, &root, false).unwrap_err();
        assert!(e.contains("has md5") && e.contains("a5533ffe4b2cd4eed94b50032da2d4c6") && e.contains("md5sums.txt"), "{e}");
        assert!(lookup("ddd17", "rec1500314184").unwrap().digest == Some(Digest::Sha256("db6cc5f389d8ec92d92c125f6c078c3ee9269814f009cbfe48a2abd90ded52fa")));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_download_with_the_wrong_digest_leaves_nothing_behind() {
        let d = scratch("bad");
        let src = d.join("served.bin");
        std::fs::write(&src, b"abd").unwrap();
        let root = d.join("root");
        let r = Remote { dataset: "toy", split: "test", file_name: "toy.bin", source: Source::Url(file_url(&src)), digest: Some(Digest::Sha256("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")), digest_source: "test" };
        let e = fetch_remote(&r, &root, true).unwrap_err();
        assert!(e.contains("sha256") && e.contains("ba7816bf"), "{e}");
        assert_eq!(std::fs::read_dir(root.join("toy")).unwrap().count(), 0);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_failed_transfer_keeps_its_partial_file_and_the_next_fetch_finishes_it() {
        let d = scratch("resume");
        let src = d.join("served.bin");
        let root = d.join("root");
        std::fs::create_dir_all(root.join("toy")).unwrap();
        let part = root.join("toy/toy.bin.part");
        std::fs::write(&part, b"abcd").unwrap();
        let sha: &'static str = Box::leak(digests_of(b"abcdefgh").into_boxed_str());
        let r = Remote { dataset: "toy", split: "test", file_name: "toy.bin", source: Source::Url(file_url(&src)), digest: Some(Digest::Sha256(sha)), digest_source: "test" };
        let e = fetch_remote(&r, &root, true).unwrap_err();
        assert!(e.contains("4 bytes kept") && e.contains("resumes"), "{e}");
        assert_eq!(std::fs::read(&part).unwrap(), b"abcd");
        std::fs::write(&src, b"abcdefgh").unwrap();
        let f = fetch_remote(&r, &root, true).unwrap();
        assert!(f.downloaded && !part.exists());
        assert_eq!(std::fs::read(&f.path).unwrap(), b"abcdefgh");
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn digests_of(b: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(b);
        hex(&h.finalize())
    }

    #[test]
    fn a_present_file_that_does_not_match_is_refused_and_kept() {
        let d = scratch("present");
        let r = Remote { dataset: "toy", split: "test", file_name: "toy.bin", source: Source::Url("file:///nonexistent"), digest: Some(Digest::Md5("900150983cd24fb0d6963f7d28e17f72")), digest_source: "test" };
        std::fs::create_dir_all(d.join("toy")).unwrap();
        std::fs::write(d.join("toy/toy.bin"), b"xyz").unwrap();
        let e = fetch_remote(&r, &d, true).unwrap_err();
        assert!(e.contains("remove the file"), "{e}");
        assert_eq!(std::fs::read(d.join("toy/toy.bin")).unwrap(), b"xyz");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_registry_names_its_splits_and_gen1_points_to_its_form() {
        assert_eq!(lookup("NMNIST", "test").unwrap().file_name, "test.zip");
        assert!(lookup("n-mnist", "val").unwrap_err().contains("n-mnist/test"));
        let d = scratch("gen1");
        let e = fetch("gen1", "test", &d, true).unwrap_err();
        assert!(e.contains("prophesee.ai") && e.contains("place the split"), "{e}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn every_remote_names_where_its_digest_came_from() {
        for r in REGISTRY {
            assert!(!r.digest_source.trim().is_empty(), "{}/{} {}", r.dataset, r.split, r.file_name);
            match (r.source, r.digest) {
                (Source::Url(u), Some(d)) => {
                    assert!(u.starts_with("https://"), "{u}");
                    let (n, v) = match d {
                        Digest::Sha256(v) => (64, v),
                        Digest::Md5(v) => (32, v),
                    };
                    assert!(v.len() == n && v.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{}/{} {}: {v}", r.dataset, r.split, r.file_name);
                }
                (Source::Url(u), None) => panic!("{u} has no digest"),
                (Source::Manual(p), _) => assert!(p.starts_with("https://"), "{p}"),
            }
        }
    }

    #[test]
    fn a_file_name_belongs_to_one_remote_and_a_split_never_mixes_sources() {
        let mut seen = std::collections::HashSet::new();
        for r in REGISTRY {
            assert!(seen.insert((r.dataset, r.file_name)), "{}/{} is listed twice", r.dataset, r.file_name);
            assert!(!r.file_name.starts_with('/') && !r.file_name.contains(".."), "{}", r.file_name);
        }
        for r in REGISTRY {
            let same: Vec<_> = REGISTRY.iter().filter(|o| o.dataset == r.dataset && o.split == r.split).collect();
            assert!(same.iter().all(|o| matches!(o.source, Source::Url(_)) == matches!(r.source, Source::Url(_))), "{}/{}", r.dataset, r.split);
        }
    }

    #[test]
    fn the_registry_holds_the_datasets_it_promises() {
        let n = names();
        for want in [
            "n-mnist/train", "n-caltech101/all", "dvs-gesture/test", "cifar10-dvs/ship", "n-imagenet-mini/train", "ecd/urban", "mvsec/indoor_flying4",
            "fred/test", "dsec/thun_01_a", "m3ed/car_urban_night_penno_small_loop_darker", "ev-imo/eval_box_npz", "etram/raw-val", "n-cars/all", "gen1/test", "1mpx/train",
            "tum-vie/mocap-6dof", "ddd20/all", "dvs-lip/all", "3et/all", "vpr/night", "ebbinnot/aedat4", "poker-dvs/test", "raw2event/10000_automobile_5_1087", "ddd17/rec1500314184", "asl-dvs/subject1", "seenic/hubble-approach-fast-centre", "edht21/dvs", "reach/all", "griffin-intrusion/day2-camera2", "uzh-fpv/indoor_45_16_davis", "eccv18-stereo/monitor1", "ced/additional_ir_filter", "eds/00_peanuts_dark",
        ] {
            assert!(n.iter().any(|x| x == want), "{want} missing");
        }
        assert_eq!(n.len(), n.iter().collect::<std::collections::HashSet<_>>().len());
        assert_eq!(parts("fred", "test").unwrap().len(), 47);
        assert_eq!(parts("fred", "train").unwrap().len(), 184);
        assert_eq!(parts("cifar10_dvs", "ship").unwrap().len(), 1);
    }

    fn three_parts(d: &Path) -> Vec<Remote> {
        let bodies: [&[u8]; 3] = [b"abc", b"message digest", b""];
        let digests = ["900150983cd24fb0d6963f7d28e17f72", "f96b697d7cb7938d525a2f31aaf161d0", "d41d8cd98f00b204e9800998ecf8427e"];
        let mut v = Vec::new();
        for i in 0..3 {
            let src = d.join(format!("served{i}.bin"));
            std::fs::write(&src, bodies[i]).unwrap();
            let name: &'static str = Box::leak(format!("sub/p{i}.bin").into_boxed_str());
            v.push(Remote { dataset: "multi", split: "all", file_name: name, source: Source::Url(file_url(&src)), digest: Some(Digest::Md5(digests[i])), digest_source: "test" });
        }
        v.push(Remote { dataset: "multi", split: "solo", file_name: "solo.bin", source: Source::Url(file_url(&d.join("served0.bin"))), digest: Some(Digest::Md5(digests[0])), digest_source: "test" });
        v
    }

    #[test]
    fn entries_checked_against_a_download_say_so() {
        for (dataset, split) in [
            ("tum-vie", "mocap-6dof"),
            ("dvs-lip", "all"),
            ("poker-dvs", "test"),
            ("3et", "all"),
            ("asl-dvs", "subject1"),
            ("raw2event", "10000_automobile_5_1087"),
            ("ebbinnot", "aedat4"),
            ("vpr", "night"),
            ("seenic", "hubble-approach-fast-centre"),
            ("edht21", "dvs"),
            ("reach", "all"),
            ("griffin-intrusion", "day2-camera2"),
            ("uzh-fpv", "indoor_45_16_davis"),
            ("eccv18-stereo", "monitor1"),
            ("ced", "additional_ir_filter"),
            ("eds", "00_peanuts_dark"),
        ] {
            for r in parts(dataset, split).unwrap() {
                assert!(r.digest_source.contains("matched"), "{dataset}/{split}");
            }
        }
    }

    #[test]
    fn fetch_refuses_a_multi_file_split_and_fetch_all_gets_every_part() {
        let d = scratch("multi");
        let table = three_parts(&d);
        let root = d.join("root");
        let e = fetch_in(&table, "multi", "all", &root, true).unwrap_err();
        assert!(e.contains("holds 3 files") && e.contains("fetch_all"), "{e}");
        assert!(!root.exists());
        let e = fetch_all_in(&table, "multi", "all", &root, false).unwrap_err();
        assert!(e.contains("download=True"), "{e}");
        let got = fetch_all_in(&table, "multi", "all", &root, true).unwrap();
        assert_eq!(got.len(), 3);
        assert!(got.iter().all(|f| f.downloaded));
        assert_eq!(std::fs::read(&got[1].path).unwrap(), b"message digest");
        assert!(got[1].path.ends_with("multi/sub/p1.bin"));
        assert_eq!(std::fs::read_dir(root.join("multi/sub")).unwrap().count(), 3);
        let again = fetch_all_in(&table, "multi", "all", &root, false).unwrap();
        assert!(again.iter().all(|f| !f.downloaded));
        assert_eq!(again.iter().map(|f| f.sha256.as_str()).collect::<Vec<_>>(), got.iter().map(|f| f.sha256.as_str()).collect::<Vec<_>>());
        let solo = fetch_in(&table, "multi", "solo", &root, true).unwrap();
        assert!(solo.downloaded && solo.path.ends_with("multi/solo.bin"));
        assert_eq!(fetch_all_in(&table, "multi", "solo", &root, false).unwrap().len(), 1);
        assert_eq!(names_in(&table), ["multi/all", "multi/solo"]);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn one_bad_part_stops_fetch_all_and_leaves_the_good_parts() {
        let d = scratch("badpart");
        let table = three_parts(&d);
        std::fs::write(d.join("served1.bin"), b"message digesu").unwrap();
        let root = d.join("root");
        let e = fetch_all_in(&table, "multi", "all", &root, true).unwrap_err();
        assert!(e.contains("md5") && e.contains("f96b697d7cb7938d525a2f31aaf161d0"), "{e}");
        assert!(root.join("multi/sub/p0.bin").exists());
        assert!(!root.join("multi/sub/p1.bin").exists() && !root.join("multi/sub/p1.bin.part").exists());
        assert!(!root.join("multi/sub/p2.bin").exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_real_multi_file_splits_error_in_fetch_and_report_every_part_in_fetch_all() {
        let e = fetch("fred", "test", Path::new("/nonexistent-root"), false).unwrap_err();
        assert!(e.contains("fetch_all") && e.contains("47"), "{e}");
        let d = scratch("realmulti");
        let e = fetch_all("fred", "test", &d, false).unwrap_err();
        assert!(e.contains("download=True") && e.contains("fred"), "{e}");
        assert!(!d.join("fred").exists());
        let one = fetch_all("n-caltech101", "annotations", &d, false).unwrap_err();
        assert!(one.contains("Caltech101_annotations.zip"), "{one}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_manual_multi_file_split_checks_each_local_part_and_points_to_the_form_for_a_missing_one() {
        let d = scratch("etram");
        let e = fetch_all("etram", "annotations", &d, true).unwrap_err();
        assert!(e.contains("docs.google.com/forms") && e.contains("place the split"), "{e}");
        let first = parts("etram", "annotations").unwrap()[0];
        let p = d.join("etram").join(first.file_name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b"not the archive").unwrap();
        let e = fetch_all("etram", "annotations", &d, true).unwrap_err();
        assert!(e.contains("sha256") && e.contains("remove the file"), "{e}");
        assert_eq!(std::fs::read(&p).unwrap(), b"not the archive");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
