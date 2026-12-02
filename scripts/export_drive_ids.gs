// SETUP REQUIRED: In the Apps Script editor left sidebar, click Services (+),
// select "Drive API", set Version to "v3", and click "Add" before running this script.
// Set FOLDER_ID below to your Google Drive event folder ID, then run exportDriveImageIds().

var FOLDER_ID = 'REPLACE_WITH_YOUR_DRIVE_FOLDER_ID';
var OUTPUT_FILENAME = 'drive_files.json';

function exportDriveImageIds() {
  if (!FOLDER_ID || FOLDER_ID === 'REPLACE_WITH_YOUR_DRIVE_FOLDER_ID') {
    throw new Error('Please set FOLDER_ID at the top of export_drive_ids.gs before running.');
  }

  var queue = [{ id: FOLDER_ID, prefix: '' }];
  var visitedFolders = {};
  var results = [];
  var pathCounts = {};
  var duplicatePaths = [];
  var foldersScanned = 0;

  while (queue.length > 0) {
    var current = queue.shift();
    var currentFolderId = current.id;
    if (visitedFolders[currentFolderId]) {
      continue;
    }
    visitedFolders[currentFolderId] = true;
    foldersScanned += 1;

    // 1. Enqueue all non-trashed subfolders inside currentFolderId
    var subFolderToken = null;
    do {
      var folderResp = Drive.Files.list({
        q:
          "'" +
          currentFolderId +
          "' in parents and mimeType = 'application/vnd.google-apps.folder' and trashed = false",
        pageSize: 1000,
        pageToken: subFolderToken,
        fields: 'nextPageToken, files(id, name, mimeType)',
        supportsAllDrives: true,
        includeItemsFromAllDrives: true,
      });

      var folders = folderResp.files || [];
      for (var i = 0; i < folders.length; i++) {
        var subPrefix = current.prefix ? current.prefix + '/' + folders[i].name : folders[i].name;
        queue.push({ id: folders[i].id, prefix: subPrefix });
      }
      subFolderToken = folderResp.nextPageToken || null;
    } while (subFolderToken);

    // 2. Collect all non-trashed image files inside currentFolderId
    var imageToken = null;
    do {
      var imageResp = Drive.Files.list({
        q: "'" + currentFolderId + "' in parents and mimeType contains 'image/' and trashed = false",
        pageSize: 1000,
        pageToken: imageToken,
        fields: 'nextPageToken, files(id, name, mimeType)',
        supportsAllDrives: true,
        includeItemsFromAllDrives: true,
      });

      var files = imageResp.files || [];
      for (var j = 0; j < files.length; j++) {
        var file = files[j];
        var fileName = file.name;
        var fileId = file.id;
        var relPath = current.prefix ? current.prefix + '/' + fileName : fileName;

        if (Object.prototype.hasOwnProperty.call(pathCounts, relPath)) {
          pathCounts[relPath] += 1;
          if (pathCounts[relPath] === 2) {
            duplicatePaths.push(relPath);
          }
          Logger.log('Duplicate path warning: "' + relPath + '" (ID: ' + fileId + ')');
        } else {
          pathCounts[relPath] = 1;
        }

        results.push({
          name: fileName,
          path: relPath,
          id: fileId,
        });
      }
      imageToken = imageResp.nextPageToken || null;
    } while (imageToken);
  }

  results.sort(function (a, b) {
    return a.path.localeCompare(b.path);
  });

  if (duplicatePaths.length > 0) {
    Logger.log(
      'WARNING: Found ' +
        duplicatePaths.length +
        ' duplicate relative path(s). Ensure paths are unique before local matching: ' +
        duplicatePaths.join(', ')
    );
  }

  var compactJson = JSON.stringify(results);
  var savedFile = saveJsonToDriveRoot_(OUTPUT_FILENAME, compactJson);

  Logger.log('Export complete (Drive API v3).');
  Logger.log('Folders scanned: ' + foldersScanned);
  Logger.log('Total image files exported: ' + results.length);
  Logger.log('Duplicate paths: ' + duplicatePaths.length);
  Logger.log('Saved file: ' + savedFile.getName() + ' (ID: ' + savedFile.getId() + ')');
}

function saveJsonToDriveRoot_(filename, content) {
  var myDrive = DriveApp.getRootFolder();
  var existing = myDrive.getFilesByName(filename);

  if (existing.hasNext()) {
    var primaryFile = existing.next();
    primaryFile.setContent(content);

    while (existing.hasNext()) {
      existing.next().setTrashed(true);
    }
    return primaryFile;
  }

  return myDrive.createFile(filename, content, MimeType.PLAIN_TEXT);
}
