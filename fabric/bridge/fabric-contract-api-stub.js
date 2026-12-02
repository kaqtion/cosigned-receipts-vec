'use strict';

// Stand-in for fabric-contract-api in the bridge's mock mode: the chaincode only needs the
// Contract base class to exist.
class Contract {}

module.exports = { Contract };
