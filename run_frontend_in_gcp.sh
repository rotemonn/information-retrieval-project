INSTANCE_NAME="instance-1"
REGION=us-central1
ZONE=us-central1-c
PROJECT_NAME="idyllic-root-516208-q7"
IP_NAME="$PROJECT_NAME-ip"
GOOGLE_ACCOUNT_NAME="rotemon" # without the @post.bgu.ac.il or @gmail.com part

# 0. Install Cloud SDK on your local machine or using Could Shell
# check that you have a proper active account listed
gcloud auth list 
# check that the right project and zone are active
gcloud config list
# if not set them
# gcloud config set project $PROJECT_NAME
# gcloud config set compute/zone $ZONE

# 1. Set up public IP
gcloud compute addresses create $IP_NAME --project=$PROJECT_NAME --region=$REGION
gcloud compute addresses list
# note the IP address printed above, that's your extrenal IP address.
INSTANCE_IP=$(gcloud compute addresses describe $IP_NAME --region=$REGION --format="get(address)")

# 2. Create Firewall rule to allow traffic to port 8080 on the instance
gcloud compute firewall-rules create default-allow-http-8080 \
  --allow tcp:8080 \
  --source-ranges 0.0.0.0/0 \
  --target-tags http-server

# 3. Create the instance.
# changed: e2-highmem-2 (16GB memory) because all the indexes and dicts are loaded to memory,
# and a 30GB disk because the indexes are 7.3GB (the default disk is 10GB)
gcloud compute instances create $INSTANCE_NAME \
  --zone=$ZONE \
  --machine-type=e2-highmem-2 \
  --boot-disk-size=30GB \
  --network-interface=address=$INSTANCE_IP,network-tier=PREMIUM,subnet=default \
  --metadata-from-file startup-script=startup_script_gcp.sh \
  --scopes=https://www.googleapis.com/auth/cloud-platform \
  --tags=http-server
# monitor instance creation log using this command. When done (4-5 minutes) terminate using Ctrl+C
gcloud compute instances tail-serial-port-output $INSTANCE_NAME --zone $ZONE

# After Ctrl+C, run steps 4-8 manually. 
# Depending on the way you ran this script, you may need to define again 
# the variables from the top (INSTANCE_NAME, etc.) in the console.
# Verify that the instance is running
gcloud compute instances list --filter="name=$INSTANCE_NAME" --format="table(name,status,zone,EXTERNAL_IP)"

# 4. Secure copy your app to the VM (assume the files are in the current directory)
# changed: we also need inverted_index_gcp.py
gcloud compute scp ./search_frontend.py ./inverted_index_gcp.py \
  ${GOOGLE_ACCOUNT_NAME}@${INSTANCE_NAME}:/home/${GOOGLE_ACCOUNT_NAME} \
  --zone ${ZONE}

# 5. SSH to your VM and start the app
gcloud compute ssh $GOOGLE_ACCOUNT_NAME@$INSTANCE_NAME --zone $ZONE

# 5b. (run in the VM, only the first time) copy the indexes and the dicts from the bucket
# to the disk of the VM. reading from the local disk is much faster than from the bucket
# mkdir -p ~/indexes
# gcloud storage cp -r gs://ir-bucket-322991910/postings_gcp gs://ir-bucket-322991910/postings_title gs://ir-bucket-322991910/postings_anchor ~/indexes/
# gcloud storage cp gs://ir-bucket-322991910/titles/id2title.pkl gs://ir-bucket-322991910/pagerank/pagerank.pkl gs://ir-bucket-322991910/pageviews/pageviews.pkl ~/
# gcloud storage cp gs://ir-bucket-322991910/doc_stats/dl_arr.npy gs://ir-bucket-322991910/doc_stats/norm_arr.npy ~/
# du -sh ~/indexes/* ~/*.pkl ~/*.npy

# 6. Verify the enviroment is all set (run in the VM)
# ~/venv/bin/python - << 'PY'
# import flask, werkzeug, numpy, pandas
# print("flask:", flask.__version__)
# print("werkzeug:", werkzeug.__version__)
# print("numpy:", numpy.__version__)
# print("pandas:", pandas.__version__)
# PY

# 7. Run the server (in the VM). loading all the data takes 1-2 minutes
nohup ~/venv/bin/python ~/search_frontend.py > ~/frontend.log 2>&1 &
# to see if it is up:
# tail ~/frontend.log

# 8. Start querying
curl "http://127.0.0.1:8080/search?query=hello"

################################################################################
# Stop the VM when you don't work on it (we don't pay for the CPU and memory when it's stopped,
# the disk with all the data stays). After start, ssh again and run step 7 again.
# gcloud compute instances stop $INSTANCE_NAME --zone $ZONE
# gcloud compute instances start $INSTANCE_NAME --zone $ZONE

################################################################################
# Clean up commands to undo the above set up and avoid unnecessary charges
gcloud compute instances delete -q $INSTANCE_NAME
# make sure there are no lingering instances
gcloud compute instances list
# delete firewall rule
gcloud compute firewall-rules delete -q default-allow-http-8080
# delete external addresses
gcloud compute addresses delete -q $IP_NAME --region $REGION
