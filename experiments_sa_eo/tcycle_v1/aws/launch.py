"""サーマルサイクリング v1（tcycle_v1）の本計算と追加実験を EC2 スポットで回す。

    python launch.py price                 # 候補の現在のスポット価格（vCPU 時間あたり）を比べる
    python launch.py start --bucket B      # 最安の組でインスタンスを1台起動（S3 に src と結果）
    python launch.py status --bucket B     # 進捗（完了ジョブ数）とインスタンスの状態
    python launch.py fetch --bucket B DIR  # 結果を DIR に落とす

インスタンスは計算が終わると自分で停止し、終了（terminate）する。
スポットが中断されたら `start` をもう一度実行すれば、S3 の結果から続きを回す。
"""
import argparse
import base64
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import boto3

PREFIX = "tcycle_v1"
TOTAL_JOBS = 48 * 2 * 192 + 768 + 896 + 8 * 64 * 16  # 本計算 + 10^9 + D=5 の走査 + D=5 の本計算
# 物理コア = vCPU の型だけ（Graviton と AMD）
CANDIDATES = {
    "ap-northeast-1": ["c7g.16xlarge", "c8g.16xlarge", "c6g.16xlarge", "c7a.16xlarge", "m7g.16xlarge"],
    "us-east-1": ["c7g.16xlarge", "c8g.16xlarge", "c6g.16xlarge", "c7a.16xlarge", "m7g.16xlarge"],
}
VCPU = 64
ROLE = "gpp-smoothing-main-ec2"
TAG = {"Key": "Name", "Value": "gpp-tcycle-v1"}
REPO = Path(__file__).resolve().parents[3]


def prices():
    rows = []
    for region, types in CANDIDATES.items():
        ec2 = boto3.client("ec2", region_name=region)
        res = ec2.describe_spot_price_history(InstanceTypes=types, ProductDescriptions=["Linux/UNIX"],
                                              StartTime=time.time() - 3600)
        seen = {}
        for p in res["SpotPriceHistory"]:
            k = (p["InstanceType"], p["AvailabilityZone"])
            if k not in seen or p["Timestamp"] > seen[k]["Timestamp"]:
                seen[k] = p
        for (t, az), p in seen.items():
            rows.append((float(p["SpotPrice"]) / VCPU, float(p["SpotPrice"]), region, az, t))
    rows.sort()
    return rows


def ensure_bucket(bucket, region="ap-northeast-1"):
    s3 = boto3.client("s3", region_name=region)
    try:
        s3.head_bucket(Bucket=bucket)
    except Exception:
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})
        s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    return s3


def ensure_role(bucket):
    iam = boto3.client("iam")
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"},
                                                     "Action": "sts:AssumeRole"}]}
    policy = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": ["s3:*"],
              "Resource": [f"arn:aws:s3:::{bucket}", f"arn:aws:s3:::{bucket}/*"]}]}
    try:
        iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=json.dumps(trust))
    except iam.exceptions.EntityAlreadyExistsException:
        pass
    iam.put_role_policy(RoleName=ROLE, PolicyName="s3-bucket", PolicyDocument=json.dumps(policy))
    try:
        iam.create_instance_profile(InstanceProfileName=ROLE)
        iam.add_role_to_instance_profile(InstanceProfileName=ROLE, RoleName=ROLE)
        time.sleep(15)  # IAM の反映待ち
    except iam.exceptions.EntityAlreadyExistsException:
        pass


def upload_src(s3, bucket):
    tar = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar.gz", "HEAD"],
                         check=True, capture_output=True).stdout
    s3.put_object(Bucket=bucket, Key=f"{PREFIX}/src.tar.gz", Body=tar)
    s3.upload_file(str(Path(__file__).with_name("instance_run.sh")), bucket, f"{PREFIX}/instance_run.sh")


def start(bucket, max_price_per_vcpu):
    """安い順に試し、空きがない（InsufficientInstanceCapacity）組は飛ばす。"""
    for row in prices()[:8]:
        try:
            return start_one(bucket, max_price_per_vcpu, row)
        except Exception as e:  # noqa: BLE001
            if "InsufficientInstanceCapacity" not in str(e):
                raise
            print("no capacity:", row[3], row[4])
    sys.exit("no capacity in the 8 cheapest choices")


def start_one(bucket, max_price_per_vcpu, row):
    per_vcpu, price, region, az, itype = row
    print(f"cheapest: {itype} {az} ${price:.4f}/h (${per_vcpu:.5f}/vCPU-h)")
    if per_vcpu > max_price_per_vcpu:
        sys.exit("spot price above limit; not starting")
    s3 = ensure_bucket(bucket)
    ensure_role(bucket)
    upload_src(s3, bucket)
    arch = "x86_64" if itype.startswith(("c7a", "c7i", "m7a")) else "arm64"
    ssm = boto3.client("ssm", region_name=region)
    ami = ssm.get_parameter(Name=f"/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-{arch}")["Parameter"]["Value"]
    user_data = f"""#!/bin/bash
aws s3 cp s3://{bucket}/{PREFIX}/instance_run.sh /root/instance_run.sh
bash /root/instance_run.sh {bucket} {PREFIX}
"""
    ec2 = boto3.client("ec2", region_name=region)
    r = ec2.run_instances(
        ImageId=ami, InstanceType=itype, MinCount=1, MaxCount=1,
        Placement={"AvailabilityZone": az},
        IamInstanceProfile={"Name": ROLE},
        InstanceInitiatedShutdownBehavior="terminate",
        InstanceMarketOptions={"MarketType": "spot", "SpotOptions": {"SpotInstanceType": "one-time",
                                                                     "InstanceInterruptionBehavior": "terminate"}},
        BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": 20, "VolumeType": "gp3",
                                                                   "DeleteOnTermination": True}}],
        UserData=user_data,
        TagSpecifications=[{"ResourceType": "instance", "Tags": [TAG]}],
    )
    iid = r["Instances"][0]["InstanceId"]
    json.dump({"region": region, "instance": iid, "type": itype, "az": az, "price": price},
              open(Path(__file__).with_name("last_launch.json"), "w"))
    print("launched", iid, region)


def status(bucket):
    s3 = boto3.client("s3", region_name="ap-northeast-1")
    done = 0
    pag = s3.get_paginator("list_objects_v2")
    finished = False
    for page in pag.paginate(Bucket=bucket, Prefix=f"{PREFIX}/out/"):
        for o in page.get("Contents", []):
            if o["Key"].endswith("results.jsonl"):
                body = s3.get_object(Bucket=bucket, Key=o["Key"])["Body"].read()
                done += body.count(b"\n")
            if o["Key"].endswith(("/DONE", "/FAILED")):
                finished = o["Key"].rsplit("/", 1)[1]
    print(f"jobs done {done}/{TOTAL_JOBS} ({100*done/TOTAL_JOBS:.1f}%), finished={finished}")
    for region in CANDIDATES:
        ec2 = boto3.client("ec2", region_name=region)
        res = ec2.describe_instances(Filters=[{"Name": "tag:Name", "Values": [TAG["Value"]]}])
        for rv in res["Reservations"]:
            for i in rv["Instances"]:
                print(region, i["InstanceId"], i["InstanceType"], i["State"]["Name"], i.get("LaunchTime"))


def fetch(bucket, dest):
    subprocess.run(["aws", "s3", "sync", f"s3://{bucket}/{PREFIX}/out", dest], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["price", "start", "status", "fetch"])
    ap.add_argument("dest", nargs="?")
    ap.add_argument("--bucket")
    ap.add_argument("--max-price-per-vcpu", type=float, default=0.04)
    a = ap.parse_args()
    if a.cmd == "price":
        for row in prices()[:12]:
            print("%.5f/vCPU-h  %.4f/h  %s %s %s" % row)
    elif a.cmd == "start":
        start(a.bucket, a.max_price_per_vcpu)
    elif a.cmd == "status":
        status(a.bucket)
    else:
        fetch(a.bucket, a.dest)
