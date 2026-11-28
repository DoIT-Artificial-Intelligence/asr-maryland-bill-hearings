#!/bin/bash
# GCE startup-script: run the fine-tune pipeline in the background as the VM's login user.
# Set FT_USER to the account that owns ~/ft (the user you ssh in as).
FT_USER=${FT_USER:-ubuntu}
sudo -u "$FT_USER" -i bash -c 'nohup bash ~/ft/pipeline.sh >> ~/pipeline.log 2>&1 < /dev/null &'
