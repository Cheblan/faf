package main

import (
	"faf/webui/internal/models"
)

type fafHeaderInfo = models.HeaderInfo

func readFafHeader(path string) (fafHeaderInfo, error) {
	return models.ReadHeader(path)
}

func checkFafCompat(path string) (fafHeaderInfo, error) {
	return models.CheckCompat(path)
}
